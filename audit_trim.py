"""Read-only cut-boundary and retained-file audit using recorded detector evidence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from audiobook_forge import detect


RATE = 8000
QUIET_RMS = detect._QUIET_RMS
QUIET_PEAK = detect._QUIET_PEAK


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def boundary_energy(path, duration, side):
    length = min(0.16, duration)
    start = duration - length if side == "tail" else 0
    args = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-ss", f"{start:.6f}",
            "-i", path, "-map", "0:a:0", "-t", f"{length:.6f}", "-ar", str(RATE),
            "-ac", "2", "-f", "f32le", "pipe:1"]
    process = subprocess.run(args, check=True, capture_output=True, timeout=45)
    pcm = np.frombuffer(process.stdout, dtype="<f4").reshape(-1, 2)
    if not np.isfinite(pcm).all() or len(pcm) < RATE // 50:
        raise ValueError("边界 PCM 样本不足或无效")
    if side == "tail":
        pcm = pcm[::-1]
    edge = pcm[:RATE // 50]
    near = pcm[:RATE * 6 // 100]
    return {
        "decoded_seconds": len(pcm) / RATE,
        "end_delta_seconds": round(length - len(pcm) / RATE, 6),
        "rms_first_20ms": np.sqrt(np.mean(edge**2, axis=0)).tolist(),
        "peak_first_20ms": np.abs(edge).max(axis=0).tolist(),
        "rms_first_60ms": np.sqrt(np.mean(near**2, axis=0)).tolist(),
        "peak_first_60ms": np.abs(near).max(axis=0).tolist(),
    }


def audit_side(row, side, settings):
    actual = row[side]
    requested = row[f"requested_{side}"]
    recorded_end = row[f"{side}_matched_end"]
    pause_frames = row[f"{side}_pause_frames"]
    original = row.get(f"detected_{side}", requested)
    pause_start = original - min(20, pause_frames // 2) / 100
    pause_end = pause_start + pause_frames / 100
    packet_duration = row["duration"] / row["packet_count"]
    issues = []
    confirmed = pause_start - 1e-5 <= actual <= pause_end + 1e-5 and actual >= recorded_end - 0.002
    if not confirmed:
        source = {"path": row["source_path"], "duration": row["source_duration"]}
        window = settings.get(side, 25.0 if side == "tail" else 45.0)
        edge = detect._read_edge(source, window, side == "tail")
        repeat_end = recorded_end + edge.end_offset
        pause = detect._find_pause(edge, round(recorded_end * detect._RATE))
        if pause is None:
            issues.append("源音频无法复核检测时的安静停顿")
        else:
            _, start, end = pause
            pause_start = start / 100 + edge.end_offset
            pause_end = end / 100 + edge.end_offset
            if not pause_start - 1e-5 <= actual <= pause_end + 1e-5:
                issues.append("实剪位置超出源音频的检测静段")
        if actual < repeat_end - 0.002:
            issues.append("实剪位置早于重复区末帧，可能残留其低幅尾沿")
    else:
        repeat_end = recorded_end

    energy = boundary_energy(row["path"], row["duration"], side)
    if max(energy["rms_first_20ms"]) > QUIET_RMS or max(energy["peak_first_20ms"]) > QUIET_PEAK:
        issues.append("裁后边缘20毫秒的声道能量超过检测静段阈值")
    if abs(energy["end_delta_seconds"]) > packet_duration + 0.001:
        issues.append("裁后边缘的解码时长偏差超过约一个 AAC 包")
    return {"actual": actual, "requested": requested, "repeat_end": repeat_end,
            "quiet_start": round(pause_start, 5), "quiet_end": round(pause_end, 5),
            "packet_seconds_approx": round(packet_duration, 6), "energy": energy, "issues": issues}


def audit(row, settings):
    result = {"number": row["number"], "path": row["path"], "issues": []}
    try:
        if not row["head"] and not row["tail"]:
            source_hash = sha256(row["source_path"])
            result_hash = sha256(row["path"])
            identical = source_hash == result_hash == row["source_sha256"]
            result.update(preserved=True, identical=identical, output_sha256=result_hash)
            if not identical:
                result["issues"].append("保留文件与原文件字节不一致")
        else:
            result["preserved"] = False
            diff = row["source_duration"] - row["duration"] - row["head"] - row["tail"]
            if abs(diff) > 0.000005:
                result["issues"].append("原始时长与裁后时长之差不等于实际裁量")
            for side in ("head", "tail"):
                result[side] = audit_side(row, side, settings)
                result["issues"].extend(f"{side} {issue}" for issue in result[side]["issues"])
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        result["issues"].append(f"质检未完成 {error}")
    return result


def _output_path(path, manifest_path, manifest):
    if path.suffix.casefold() != ".json" or path.is_symlink() or path.is_dir():
        raise ValueError("质检输出须为普通 .json 文件")
    output = path.resolve()
    if manifest.get("input") and output.is_relative_to(Path(manifest["input"]).resolve()):
        raise ValueError("质检输出不可位于音源目录")
    protected = [manifest_path]
    protected.extend(Path(row[key]) for row in manifest["episodes"] for key in ("source_path", "path") if row.get(key))
    protected.extend(Path(volume["path"]) for volume in manifest.get("volumes", []) if volume.get("path"))
    if any(output == source.resolve() or (output.exists() and source.exists() and output.samefile(source))
           for source in protected):
        raise ValueError("质检输出不可与输入清单或音频文件重合")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("并发数须为正数")
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        output = _output_path(args.out, args.manifest, manifest)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    settings = manifest.get("settings", {})
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for result in pool.map(lambda row: audit(row, settings), manifest["episodes"]):
            results.append(result)
            if len(results) % 100 == 0:
                print(f"裁后质检 {len(results)}/{len(manifest['episodes'])}", file=sys.stderr, flush=True)
    summary = {
        "episodes": len(results),
        "trimmed": sum(result.get("preserved") is False for result in results),
        "preserved_identical": sum(result.get("identical") is True for result in results),
        "flagged": {result["number"]: result["issues"] for result in results if result["issues"]},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".trim-audit-", dir=output.parent) as directory:
        pending = Path(directory) / output.name
        pending.write_text(json.dumps({"summary": summary, "episodes": results}, ensure_ascii=False,
                                      allow_nan=False, indent=2) + "\n", encoding="utf-8")
        pending.replace(output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(summary["flagged"]))


if __name__ == "__main__":
    sys.exit(main())

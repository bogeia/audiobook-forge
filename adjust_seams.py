"""Verify proposed AAC seam adjustments and write a separate detection manifest."""

import argparse
from fractions import Fraction
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import forge
from audiobook_forge import detect, media


def _clip(source, output, packets, first, stop, *, physical=False):
    bitstream = (f"trim=start={first}:start_type=pkt_index:end={stop}:end_type=pkt_index:trim_packets=0,"
                 "setts=pts=PTS-STARTPTS:dts=DTS-STARTDTS")
    media._run("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", "-copyts",
               "-ignore_editlist", str(int(physical)), "-i", source, "-map", "0:a:0", "-c:a", "copy",
               "-bsf:a", bitstream, "-use_editlist", "0", "-f", "ipod", output)
    actual = media.packets(output, ignore_editlist=True)
    media._verify_payload(source, output, packets[first:stop], actual)
    return actual


def _test_pair(left, right, left_packets, right_packets, output, tick):
    concat = output.with_suffix(".ffconcat")
    micros = round(sum(packet.duration for packet in left_packets) * tick * 1_000_000)
    concat.write_text(f"ffconcat version 1.0\nfile '{left.name}'\nduration {micros}us\nfile '{right.name}'\n",
                      encoding="ascii")
    media._run("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", "-f", "concat", "-i", concat,
               "-map", "0:a:0", "-c:a", "copy", "-use_editlist", "0", "-f", "ipod", output)
    packets = media.packets(output, ignore_editlist=True)
    media._verify_payload(left, output, left_packets, packets[:len(left_packets)])
    media._verify_payload(right, output, right_packets, packets[len(left_packets):])
    try:
        media.decode(output)
    except ValueError as error:
        return str(error)
    return ""


def _adjust_head(row, left, right, suggestion, settings, window, work):
    if not (row["head"] > 0 and row["tail"] > 0 and right["verified"] and left["verified"]
            and row["source_sha256"] == right["source_sha256"]
            and row["source_path"] == right["source_path"]
            and (row["head"], row["tail"]) == (right["requested_head"], right["requested_tail"])):
        raise ValueError("建议与已经验证的裁切记录不匹配")
    if left["extradata_hash"] != right["extradata_hash"] or left["time_base"] != right["time_base"]:
        raise ValueError("该接缝两侧的 AAC 配置或时基不同")
    source_path = Path(row["source_path"])
    left_path, right_path = Path(left["path"]), Path(right["path"])
    for path, expected in ((source_path, row["source_sha256"]), (left_path, left["output_sha256"]),
                           (right_path, right["output_sha256"])):
        if forge._fingerprint(path)["sha256"] != expected:
            raise ValueError(f"文件摘要与回执不同：{path}")

    old, new = suggestion["original_packet_start"], suggestion["adjusted_packet_start"]
    if not 0 <= new < old == right["packet_start"]:
        raise ValueError("建议须在已有切点前保留完整 AAC 包")
    original = media.packets(source_path)
    source = media.probe(source_path)
    start = source["start_pts"]
    tick = Fraction(source["time_base"])
    before = float((original[old].pts - start) * tick)
    after = float((original[new].pts - start) * tick)
    proposed = float((original[new].pts - start + Fraction(1, 2)) * tick)
    retained = media._choose_packets(
        original, start, start + source["duration_ts"],
        math.floor(Fraction(str(proposed)) / tick), math.floor(Fraction(str(row["tail"])) / tick),
    )
    if retained != (new, right["packet_stop"]) or not 0 < proposed < row["head"]:
        raise ValueError("新切点未产生预期的整包区间")

    edge = detect._read_edge(source, settings["head"], False)
    matched_end = row["head_matched_end"]
    pause = detect._find_pause(edge, round(matched_end * detect._RATE))
    if pause is None:
        raise ValueError("无法复核片头切点所在的安静停顿")
    _, quiet_start, quiet_end = pause
    quiet_start /= 100
    quiet_end /= 100
    if not (matched_end < after < before and quiet_start <= after and before <= quiet_end):
        raise ValueError("调整会越过匹配区末端或已确认的静段")

    left_file, old_file, new_file = (work / name for name in ("left.m4a", "old.m4a", "new.m4a"))
    left_audio = media.packets(left_path, ignore_editlist=True)
    right_audio = media.packets(right_path, ignore_editlist=True)
    count = min(window, len(right_audio))
    left_clip = _clip(left_path, left_file, left_audio, max(0, len(left_audio) - window), len(left_audio), physical=True)
    old_clip = _clip(right_path, old_file, right_audio, 0, count, physical=True)
    new_clip = _clip(source_path, new_file, original, new, old + count)
    failure = _test_pair(left_file, old_file, left_clip, old_clip, work / "before.m4a", tick)
    if "[aac @" not in failure:
        raise ValueError("原裁后接缝未复现 AAC 解码错误")
    remaining = _test_pair(left_file, new_file, left_clip, new_clip, work / "after.m4a", tick)
    if remaining:
        raise ValueError(f"保留建议 AAC 包后仍报错：{remaining}")

    row.setdefault("detected_head", row["head"])
    row.setdefault("detected_tail", row["tail"])
    row.setdefault("seam_adjustments", []).append({
        "previous_episode": left["number"], "side": "head",
        "requested_before": row["head"], "requested_after": proposed,
        "actual_before": before, "actual_after": after,
        "packet_start_before": old, "packet_start_after": new, "packets_retained": old - new,
        "matched_end": matched_end, "quiet_start": quiet_start, "quiet_end": quiet_end,
        "failure": failure, "retest": "保留源 AAC 静段包后，原失败接缝严格解码通过",
    })
    row["head"] = proposed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detect", type=Path, required=True)
    parser.add_argument("--trim", type=Path, required=True)
    parser.add_argument("--suggestions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        detection, trims, scan = (forge._read(path) for path in (args.detect, args.trim, args.suggestions))
        if (detection["key"], detection["input"]) != (trims["key"], trims["input"]):
            raise ValueError("检测清单与裁切清单来自不同运行")
        output = args.out.absolute()
        if (output.suffix.casefold() != ".json" or output.is_symlink()
                or output.resolve().is_relative_to(Path(detection["input"]).resolve())
                or any(output.resolve() == path.resolve() for path in (args.detect, args.trim, args.suggestions))):
            raise ValueError("请指定独立的结果 JSON，位置须在音源目录之外")
        suggestions = scan["adjustments"]
        window = int(scan.get("window_packets", 65))
        if window < 1 or len({item["right"] for item in suggestions}) != len(suggestions):
            raise ValueError("接缝检测窗口或建议集号无效")
        rows = {row["number"]: row for row in detection["episodes"]}
        receipts = {row["number"]: row for row in trims["episodes"]}
        output.parent.mkdir(parents=True, exist_ok=True)
        for suggestion in suggestions:
            left, right = suggestion["left"], suggestion["right"]
            if left + 1 != right:
                raise ValueError(f"第 {left}、{right} 集不相邻")
            with TemporaryDirectory(prefix=".seam-", dir=output.parent) as directory:
                try:
                    _adjust_head(rows[right], receipts[left], receipts[right], suggestion,
                                 detection["settings"], window, Path(directory))
                except (OSError, ValueError, KeyError, IndexError) as error:
                    raise ValueError(f"第 {left}→{right} 集接缝：{error}") from error
        forge._save(output, detection, output.parent.resolve())
        print(f"已复核 {len(suggestions)} 处接缝，检测清单写入 {output}")
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f"接缝调整失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

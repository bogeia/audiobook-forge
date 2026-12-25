"""Strictly decode neighboring AAC packet windows and report safe adjustment candidates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import groupby, pairwise
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from audiobook_forge import volumes


PACKETS = 65
_FILE_TYPE = volumes._atom(b"ftyp", b"M4A \x00\x00\x02\x00M4A isomiso2")


@dataclass(frozen=True)
class _Headers:
    movie: bytes
    track: bytes
    media: bytes
    handler: bytes
    media_info: bytes


@dataclass(frozen=True)
class Window:
    headers: _Headers
    description: bytes
    asc: str | None
    packets: tuple[bytes, ...]
    lengths: tuple[int, ...]


def _table(path):
    atoms = list(volumes._atoms(volumes._movie(path)[2]))
    audio = [dict(volumes._atoms(track)) for kind, track in atoms
             if kind == b"trak" and volumes._audio_sample_table(track) is not None]
    if len(audio) != 1:
        raise ValueError(f"应有一条音轨：{path}")
    track = audio[0]
    media = dict(volumes._atoms(track[b"mdia"]))
    info = dict(volumes._atoms(media[b"minf"]))
    headers = _Headers(dict(atoms)[b"mvhd"], track[b"tkhd"], media[b"mdhd"], media[b"hdlr"],
                       volumes._atom(b"smhd", info[b"smhd"]) + volumes._atom(b"dinf", info[b"dinf"]))
    return headers, dict(volumes._atoms(info[b"stbl"]))


def _words(data):
    return struct.unpack(f">{len(data) // 4}I", data)


def _entries(data, width):
    flags, count, *values = _words(data)
    if flags or len(values) != count * width:
        raise ValueError("无效的音频采样表")
    return [values[index:index + width] for index in range(0, len(values), width)]


def packet_window(path, start, stop, *, asc=None):
    """Read AAC payloads and durations by physical packet index, ignoring MP4 edits."""
    path = Path(path)
    headers, table = _table(path)
    if table[b"stsd"][:8] != volumes._table(1):
        raise ValueError(f"需要一项 AAC 采样描述：{path}")
    flags, size, count, *sizes = _words(table[b"stsz"])
    if flags or len(sizes) != (0 if size else count):
        raise ValueError(f"无效的 AAC 包长度采样表：{path}")
    if size:
        sizes = [size] * count
    first, end, _ = slice(start, stop).indices(count)
    if first >= end:
        raise ValueError(f"AAC 区间不含采样：{path}")

    chunk_map = _entries(table[b"stsc"], 3)
    if not chunk_map or chunk_map[0][0] != 1 or any(samples <= 0 or description != 1
                                                     for _, samples, description in chunk_map):
        raise ValueError(f"无效的 AAC 分块采样表：{path}")
    if b"stco" in table:
        offsets = [offset for offset, in _entries(table[b"stco"], 1)]
    else:
        offsets = [(high << 32) + low for high, low in _entries(table[b"co64"], 2)]

    packets = []
    cursor = mapping = 0
    with path.open("rb") as audio:
        for chunk, offset in enumerate(offsets, 1):
            if mapping + 1 < len(chunk_map) and chunk_map[mapping + 1][0] == chunk:
                mapping += 1
            next_cursor = cursor + chunk_map[mapping][1]
            begin, stop = max(first, cursor), min(end, next_cursor)
            if begin < stop:
                audio.seek(offset + sum(sizes[cursor:begin]))
                packets.extend(audio.read(length) for length in sizes[begin:stop])
            cursor = next_cursor
            if cursor >= end:
                break

    lengths = []
    cursor = 0
    for repeats, duration in _entries(table[b"stts"], 2):
        next_cursor = cursor + repeats
        overlap = min(end, next_cursor) - max(first, cursor)
        if overlap > 0:
            lengths.extend([duration] * overlap)
        cursor = next_cursor
        if cursor >= end:
            break
    if (len(lengths) != end - first or len(packets) != len(lengths) or min(lengths) <= 0
            or any(not data or len(data) != expected for data, expected in zip(packets, sizes[first:end], strict=True))):
        raise ValueError(f"无法完整读取 AAC 包：{path}")
    return Window(headers, table[b"stsd"][8:], asc, tuple(packets), tuple(lengths))


def _write_pair(left, right, path):
    atom, table = volumes._atom, volumes._table
    movie_rate, _ = volumes._clock(left.headers.movie)
    rate, _ = volumes._clock(left.headers.media)
    if rate != volumes._clock(right.headers.media)[0]:
        raise ValueError("相邻 AAC 包采样时基不一致")
    # Use the same configuration identity as the delivery muxer.
    left_description = left.asc or left.description
    right_description = right.asc or right.description
    descriptions = [left.description] if left_description == right_description else [left.description, right.description]
    packets = left.packets + right.packets
    lengths = left.lengths + right.lengths
    durations = [struct.pack(">II", sum(1 for _ in group), length) for length, group in groupby(lengths)]
    start = len(_FILE_TYPE) + 8
    offsets = (start, start + sum(map(len, left.packets)))
    sample_table = b"".join((
        atom(b"stsd", table(len(descriptions)) + b"".join(descriptions)),
        atom(b"stts", table(len(durations)) + b"".join(durations)),
        atom(b"stsc", table(2) + struct.pack(">6I", 1, len(left.packets), 1, 2, len(right.packets), len(descriptions))),
        atom(b"stsz", struct.pack(f">{3 + len(packets)}I", 0, 0, len(packets), *map(len, packets))),
        atom(b"stco", table(2) + struct.pack(">2I", *offsets)),
    ))
    duration = sum(lengths)
    movie_duration = round(Fraction(duration * movie_rate, rate))
    media = atom(b"mdhd", volumes._set_duration(left.headers.media, 16, duration))
    media += atom(b"hdlr", left.headers.handler)
    media += atom(b"minf", left.headers.media_info + atom(b"stbl", sample_table))
    track = atom(b"tkhd", volumes._set_duration(left.headers.track, 20, movie_duration)) + atom(b"mdia", media)
    movie = atom(b"mvhd", volumes._set_duration(left.headers.movie, 16, movie_duration)) + atom(b"trak", track)
    path.write_bytes(_FILE_TYPE + atom(b"mdat", b"".join(packets)) + atom(b"moov", movie))


def test_pair(left, right, directory=None):
    """Return FFmpeg diagnostics from a physical seam decode, or an empty string."""
    with TemporaryDirectory(dir=directory, prefix="aac-seam-") as temp:
        path = Path(temp) / "seam.m4a"
        _write_pair(left, right, path)
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode", "-ignore_editlist", "1",
             "-i", path, "-map", "0:a:0", "-abort_on", "empty_output", "-f", "null", "-"],
            capture_output=True, text=True, timeout=40,
        )
    return result.stderr.strip() or (f"FFmpeg exit {result.returncode}" if result.returncode else "")


def _candidates(left, right, before, after, error):
    if not right["head"] or not right["tail"]:
        return []
    first = right["packet_start"]
    proposed = right.get("detected_head", right["requested_head"])
    quiet_frames = right["head_pause_frames"]
    quiet_start = proposed - min(20, quiet_frames // 2) / 100
    quiet_end = quiet_start + quiet_frames / 100
    lower = max(quiet_start, right["head_matched_end"])
    rate = right["sample_rate"]
    ahead = min(5, first)
    if not ahead:
        return []
    origin = packet_window(right["source_path"], first - ahead, first + len(after.packets),
                           asc=right["extradata_hash"])
    if origin.packets[ahead:] != after.packets or origin.lengths[ahead:] != after.lengths:
        raise ValueError("现有片头的 AAC 包与音源的记录区间不同")
    candidates = []
    for delta in range(1, ahead + 1):
        start = ahead - delta
        head = right["head"] - sum(origin.lengths[start:ahead]) / rate
        if not lower <= head <= quiet_end:
            break
        alternative = replace(origin, packets=origin.packets[start:], lengths=origin.lengths[start:])
        retest = test_pair(before, alternative)
        # Choose an interior request so the trim stage's rounding keeps this packet.
        candidates.append({
            "left": left["number"], "right": right["number"], "original_packet_start": first,
            "adjusted_packet_start": first - delta, "removed_head_seconds": head,
            "suggested_requested_head": head + 2 / rate, "original_requested_head": proposed,
            "head_pause_start": round(quiet_start, 5), "head_pause_end": round(quiet_end, 5),
            "head_matched_end": right["head_matched_end"], "observed_stderr": error, "retest_stderr": retest,
        })
        if not retest:
            break
    return candidates


def _windows(row):
    path, asc = row["path"], row["extradata_hash"]
    return row["number"], (packet_window(path, 0, PACKETS, asc=asc), packet_window(path, -PACKETS, None, asc=asc))


def _scan(pair, windows):
    left, right = pair
    a, b = left["number"], right["number"]
    result = {"left": a, "right": b}
    if volumes._configuration(left) != volumes._configuration(right):
        return {**result, "skipped": "incompatible ASC"}
    before, after = windows[a][1], windows[b][0]
    error = test_pair(before, after)
    result.update(double_trim=bool(left["head"] and left["tail"] and right["head"] and right["tail"]), stderr=error)
    if error:
        print(f"{a}→{b}: {error}", file=sys.stderr, flush=True)
        try:
            result["candidates"] = _candidates(left, right, before, after, error)
        except (OSError, ValueError, KeyError) as exception:
            result.update(candidates=[], candidate_error=str(exception))
    return result


def scan(rows, jobs=8):
    rows = sorted(rows, key=lambda row: row["number"])
    if not rows or len({row["number"] for row in rows}) != len(rows):
        raise ValueError("裁切清单为空或存在重复集号")
    results = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        windows = dict(pool.map(_windows, rows))
        for result in pool.map(lambda pair: _scan(pair, windows), pairwise(rows)):
            results.append(result)
            if len(results) % 100 == 0:
                print(f"检查接缝 {len(results)}/{len(rows) - 1}", file=sys.stderr, flush=True)
    checks = [result for result in results if "skipped" not in result]
    failures = [result for result in checks if result["stderr"]]
    adjustments = [item for failure in failures for item in failure["candidates"] if not item["retest_stderr"]]
    summary = {"adjacent": len(results), "tested": len(checks), "skipped": len(results) - len(checks),
               "tested_double_trim": sum(result["double_trim"] for result in checks),
               "failures": len(failures), "adjusted_candidates": len(adjustments)}
    return {"summary": summary, "failures": failures, "adjustments": adjustments, "pairs": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_bytes())
        output = args.out.resolve()
        if (args.out.suffix.casefold() != ".json" or args.out.is_symlink() or output.is_dir()
                or output == args.manifest.resolve()
                or (output.exists() and output.samefile(args.manifest))
                or (manifest.get("input") and output.is_relative_to(Path(manifest["input"]).resolve()))):
            raise ValueError("接缝报告须写入音源目录外、区别于输入清单的普通 .json 文件")
        if output.exists() and any(output.samefile(path) for row in manifest["episodes"]
                                   for path in (row["source_path"], row["path"]) if Path(path).exists()):
            raise ValueError("接缝报告不可覆盖音频文件")
        data = scan(manifest["episodes"], args.jobs)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=".seam-report-") as folder:
            pending = Path(folder) / output.name
            pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
            pending.replace(output)
    except (OSError, ValueError, KeyError, struct.error, subprocess.SubprocessError) as error:
        parser.error(str(error))
    print(json.dumps(data["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

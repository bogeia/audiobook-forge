"""Read, cut, and verify the audiobook's AAC files without re-encoding."""

from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import NamedTuple


class Packet(NamedTuple):
    pts: int
    duration: int
    size: int
    pos: int
    skip_samples: int = 0
    discard_padding: int = 0
    discard: bool = False
    new_extradata: bool = False


def _run(*args: str | Path) -> bytes:
    result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True)
    if result.returncode or result.stderr:
        detail = result.stderr.decode(errors="replace").strip()
        raise ValueError(f"{args[0]}: {detail or f'exit {result.returncode}'}")
    return result.stdout


def probe(path: Path) -> dict:
    """Report audio duration, decoder configuration, and container metadata."""
    path = path.resolve(strict=True)
    info = json.loads(_run(
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-show_chapters",
        "-show_data_hash", "sha256", "-of", "json", path,
    ))
    streams = info["streams"]
    audio = [stream for stream in streams if stream["codec_type"] == "audio"]
    if len(audio) != 1:
        raise ValueError(f"需要恰好一条音轨（找到 {len(audio)} 条）：{path}")
    stream, container = audio[0], info["format"]
    duration = float(stream["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"音轨时长无效：{path}")
    return {
        "path": str(path),
        "duration": duration,
        "size": path.stat().st_size,
        "codec": stream["codec_name"],
        "profile": stream.get("profile"),
        "sample_rate": int(stream["sample_rate"]),
        "channels": stream["channels"],
        "channel_layout": stream.get("channel_layout"),
        "codec_tag": stream.get("codec_tag_string"),
        "bitrate": int(stream["bit_rate"]) if "bit_rate" in stream else None,
        "extradata_hash": stream.get("extradata_hash"),
        "time_base": stream["time_base"],
        "start_pts": stream["start_pts"],
        "duration_ts": stream["duration_ts"],
        "initial_padding": stream.get("initial_padding", 0),
        "seek_preroll": stream.get("seek_preroll", 0),
        "cover": any(item.get("disposition", {}).get("attached_pic") for item in streams),
        "tags": container.get("tags", {}),
        "audio_streams": len(audio),
        "streams": streams,
        "chapters": info.get("chapters", []),
        "format": container,
    }


def decode(path: Path) -> None:
    """Decode the entire audio stream and raise on an error or empty output."""
    _run(
        "ffmpeg", "-v", "error", "-nostdin", "-xerror", "-err_detect", "explode",
        "-i", path, "-map", "0:a:0", "-abort_on", "empty_output", "-f", "null", "-",
    )


def inspect_source(path: Path, number: int) -> dict:
    """Read one source episode and check that its whole audio stream decodes."""
    info = probe(path)
    if info["codec"] != "aac" or not info["extradata_hash"]:
        raise ValueError(f"音源缺少可用的 AAC 配置：{path}")
    audio = next(stream for stream in info["streams"] if stream["codec_type"] == "audio")
    tags = dict(audio.get("tags", {})) | info["tags"]
    title = next(
        (value for key, value in tags.items() if key.casefold() == "title" and value.strip()),
        path.stem,
    )
    decode(path)
    return {**info, "number": number, "title": title, "tags": tags}


def packets(path: Path, *, ignore_editlist: bool = False, allow_configuration_changes: bool = False) -> list[Packet]:
    """Read AAC packet times and byte ranges from the M4A sample table."""
    data = _run(
        "ffprobe", "-v", "error", "-ignore_editlist", str(int(ignore_editlist)),
        "-select_streams", "a:0", "-show_packets",
        "-show_entries",
        "packet=pts,dts,duration,size,pos,flags:packet_side_data=side_data_type,skip_samples,discard_padding",
        "-of", "compact=p=0", path,
    )
    result = []
    for line in data.splitlines():
        fields = {
            key.rsplit(b":", 1)[-1]: value
            for key, value in (entry.split(b"=", 1) for entry in line.split(b"|"))
        }
        packet = Packet(
            int(fields[b"pts"]), int(fields[b"duration"]), int(fields[b"size"]),
            int(fields[b"pos"]), int(fields.get(b"skip_samples", 0)),
            int(fields.get(b"discard_padding", 0)), b"D" in fields[b"flags"], b"New Extradata" in line,
        )
        if (int(fields[b"dts"]) != packet.pts or packet.duration <= 0
                or packet.size <= 0 or packet.pos < 0 or (packet.new_extradata and not allow_configuration_changes)):
            raise ValueError(f"AAC 包的位置、时戳或配置无效：{path}")
        result.append(packet)
    if not result:
        raise ValueError(f"没有可验证的 AAC 包：{path}")
    return result


def _choose_packets(
    source: list[Packet], start: int, end: int, head: int, tail: int,
) -> tuple[int, int]:
    frame = Counter(packet.duration for packet in source).most_common(1)[0][0]
    complete = [
        i for i, packet in enumerate(source)
        if start <= packet.pts and packet.pts + frame <= end and packet.duration == frame
        and not (packet.skip_samples or packet.discard_padding or packet.discard)
    ]
    if not complete:
        raise ValueError("音源没有完整的 AAC 包")
    begin_at = start + head
    end_at = end - tail
    first = next((i for i in reversed(complete) if source[i].pts <= begin_at), complete[0])
    last = next((i for i in complete if source[i].pts + frame >= end_at), complete[-1])
    if (first > last or abs(source[first].pts - begin_at) > frame
            or abs(source[last].pts + frame - end_at) > frame
            or any(b != a + 1 for a, b in zip(complete, complete[1:]) if first <= a < last)
            or any(packet.pts != source[first].pts + i * frame
                   for i, packet in enumerate(source[first:last + 1]))):
        raise ValueError("裁切边界附近没有连续、完整的 AAC 包")
    return first, last + 1


def _verify_payload(
    source: Path, output: Path, expected: list[Packet], actual: list[Packet],
) -> str:
    if len(expected) != len(actual):
        raise ValueError("输出 AAC 包数量和原始保留区间不一致")
    digest = hashlib.sha256()
    with source.open("rb") as origin, output.open("rb") as result:
        for index, (before, after) in enumerate(zip(expected, actual, strict=True)):
            origin.seek(before.pos)
            result.seek(after.pos)
            payload = result.read(after.size)
            if before.size != len(payload) or origin.read(before.size) != payload:
                raise ValueError(f"第 {index + 1} 个输出 AAC 包与源区间不一致")
            digest.update(payload)
    return digest.hexdigest()


def trim(row: dict, output: Path, head: float, tail: float) -> dict:
    """Stream-copy a verified episode, with cuts aligned to full AAC packets."""
    source = Path(row["path"]).resolve(strict=True)
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    stat = source.stat()
    if stat.st_size != row["size"] or stat.st_mtime_ns != row.get("mtime_ns", stat.st_mtime_ns):
        raise ValueError(f"音源在扫描后发生变化：{source}")
    if not all(math.isfinite(cut) and cut >= 0 for cut in (head, tail)):
        raise ValueError("裁切时长须为有限的非负数")
    tick = Fraction(row["time_base"])
    start = row["start_pts"]
    end = start + row["duration_ts"]
    if (Fraction(str(head)) + Fraction(str(tail))) / tick >= end - start:
        raise ValueError("裁切会删除整条音轨")

    original = packets(source)
    unchanged = head == tail == 0
    container_sha256 = None
    if unchanged:
        first, stop = 0, len(original)
        with source.open("rb") as origin, output.open("xb") as result:
            shutil.copyfileobj(origin, result)
        with source.open("rb") as origin, output.open("rb") as result:
            container_sha256 = hashlib.file_digest(result, "sha256").hexdigest()
            if hashlib.file_digest(origin, "sha256").hexdigest() != container_sha256:
                raise ValueError("整集复制后文件摘要与音源不一致")
    else:
        first, stop = _choose_packets(
            original, start, end, math.floor(Fraction(str(head)) / tick),
            math.floor(Fraction(str(tail)) / tick),
        )
        bitstream_filter = (
            f"trim=start={first}:start_type=pkt_index:end={stop}:end_type=pkt_index:trim_packets=0,"
            "setts=pts=PTS-STARTPTS:dts=DTS-STARTDTS"
        )
        _run(
            "ffmpeg", "-v", "error", "-nostdin", "-n", "-xerror", "-copyts", "-i", source,
            "-map", "0:a:0", "-map_chapters", "-1", "-c:a", "copy", "-bsf:a", bitstream_filter,
            "-use_editlist", "0", "-movflags", "+faststart", "-f", "ipod", output,
        )

    info = probe(output)
    config = ("codec", "extradata_hash", "sample_rate", "channels", "channel_layout", "codec_tag", "time_base")
    if any(info[key] != row[key] for key in config):
        raise ValueError(f"输出与音源的 AAC 配置不同：{output}")
    kept = original[first:stop]
    actual = original if unchanged else packets(output)
    if not unchanged:
        offset = kept[0].pts
        expected_duration = kept[-1].pts + kept[-1].duration - offset
        if (info["start_pts"] != 0 or info["duration_ts"] != expected_duration
                or info["cover"] or len(info["streams"]) != 1 or len(kept) != len(actual)
                or any(after.pts != before.pts - offset or after.duration != before.duration
                       or after.skip_samples or after.discard_padding or after.discard
                       for before, after in zip(kept, actual))):
            raise ValueError(f"输出 AAC 包的时间轴与裁切区间不一致：{output}")
        head = float((offset - start) * tick)
        tail = float((end - kept[-1].pts - kept[-1].duration) * tick)
    audio_sha256 = _verify_payload(source, output, kept, actual)
    decode(output)
    return {
        **info, "head": head, "tail": tail, "source_profile": row["profile"],
        "packet_count": len(actual), "packet_start": first, "packet_stop": stop,
        "audio_sha256": audio_sha256, "container_sha256": container_sha256,
    }

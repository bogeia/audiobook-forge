"""Partition and validate lossless, chaptered M4B volumes."""

from fractions import Fraction
import hashlib
from itertools import groupby
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
from typing import NamedTuple

from . import media


_AAC_FIELDS = (
    "codec", "sample_rate", "channels", "channel_layout", "codec_tag", "time_base",
)
_SWITCHABLE_AAC = {
    "SHA256:93fc6fbe264ce2f43f6e5eb4524d34ab2080cd421e6169fdac75a146c7edd9bc",
    "SHA256:d21566e5c1eedf61c7208b469bbf0f5b515fc9e3e184174add48731d376fcc2f",
}


def _configuration(row: dict) -> tuple:
    layout = tuple(row.get(key) for key in _AAC_FIELDS)
    asc = row.get("extradata_hash")
    if layout == ("aac", 44100, 2, "stereo", "mp4a", "1/44100") and asc in _SWITCHABLE_AAC:
        return layout
    return (*layout, asc)


def _ordered(rows: list[dict]) -> list[dict]:
    ordered = sorted(rows, key=lambda row: row["number"])
    if len({row["number"] for row in ordered}) != len(ordered):
        raise ValueError("存在重复集号")
    return ordered


def split(
    rows: list[dict], min_count: int = 50, max_count: int = 100, hours: float = 12.5,
) -> list[list[dict]]:
    """Balance whole episodes within continuous runs of compatible AAC configurations."""
    if not (0 < min_count <= max_count and math.isfinite(hours) and hours > 0):
        raise ValueError("分卷集数和目标时长必须为正，且最少集数不能超过最多集数")
    volumes = []
    target = hours * 3600
    for _, sequence in groupby(_ordered(rows), key=_configuration):
        block = list(sequence)
        prefix = [0.0]
        for row in block:
            duration = row["duration"]
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"第 {row['number']} 集的时长无效")
            prefix.append(prefix[-1] + duration)

        minimum = min(min_count, len(block) // math.ceil(len(block) / max_count))
        costs = {0: ((0.0, 0.0), 0)}
        for stop in range(minimum, len(block) + 1):
            options = []
            for start in range(max(0, stop - max_count), stop - minimum + 1):
                if start in costs:
                    duration = prefix[stop] - prefix[start]
                    outside = max(target * 0.8 - duration, duration - target * 1.2, 0.0)
                    previous_outside, previous_distance = costs[start][0]
                    options.append(((previous_outside + outside**2,
                                     previous_distance + (target - duration)**2), start))
            if options:
                costs[stop] = min(options)

        block_volumes = []
        stop = len(block)
        while stop:
            start = costs[stop][1]
            block_volumes.append(block[start:stop])
            stop = start
        volumes.extend(reversed(block_volumes))
    return volumes


class _Episode(NamedTuple):
    row: dict
    path: Path
    media_length: int
    skip: int
    duration: int
    preroll: int = 0

    @property
    def presented_duration(self) -> int:
        return self.duration + self.preroll


def _episode(row: dict, rate: int) -> _Episode:
    path = Path(row["path"]).resolve(strict=True)
    skip = row.get("initial_padding", 0)
    duration = row["duration_ts"]
    if (path.stat().st_size != row["size"] or row["start_pts"] != 0
            or skip < 0 or duration <= 0
            or abs(row["duration"] - duration / rate) > 0.000001):
        raise ValueError(f"第 {row['number']} 集的文件或音轨时间不一致：{path}")
    length = duration
    if skip or row.get("container_sha256"):
        last = media.packets(path, ignore_editlist=True)[-1]
        length = last.pts + last.duration
        if skip + duration > length:
            duration = _playable_duration(path, rate, skip, duration, last)
    return _Episode(row, path, length, skip, duration)


def _prepare_episodes(rows: list[dict], rate: int) -> list[_Episode]:
    episodes = []
    previous_asc = rows[0]["extradata_hash"]
    for row in rows:
        episode = _episode(row, rate)
        asc = row["extradata_hash"]
        if asc != previous_asc and episode.skip:
            # AVFoundation initializes the new decoder if its first silent sample precedes the edit.
            pcm = media._run("ffmpeg", "-v", "error", "-nostdin", "-xerror", "-err_detect", "explode",
                             "-ignore_editlist", "1", "-i", episode.path, "-map", "0:a:0", "-frames:a", "1",
                             "-c:a", "pcm_s32le", "-ac", "2", "-ar", str(rate), "-f", "s32le", "-")
            if pcm[:8] != b"\0" * 8:
                raise ValueError(f"第 {row['number']} 集的新 AAC 配置首采样未验证为双声道静音")
            episode = episode._replace(preroll=1)
        episodes.append(episode)
        previous_asc = asc
    return episodes


def _ffmetadata(episodes: list[_Episode], rate: int) -> str:
    lines = [";FFMETADATA1"]
    start = 0
    for episode in episodes:
        end = start + episode.presented_duration
        title = episode.row["title"].translate({ord(ch): "\\" + ch for ch in "\\=;#\n"})
        lines.extend(("[CHAPTER]", f"TIMEBASE=1/{rate}", f"START={start}", f"END={end}", f"title={title}"))
        start = end
    return "\n".join(lines) + "\n"


def _atoms(data: bytes):
    cursor = 0
    while cursor < len(data):
        size, kind = struct.unpack_from(">I4s", data, cursor)
        if size < 8 or cursor + size > len(data):
            raise ValueError(f"M4B 元数据原子长度无效：{kind!r}")
        yield kind, data[cursor + 8:cursor + size]
        cursor += size


def _atom(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I4s", 8 + len(data), kind) + data


def _set_duration(data: bytes, offset: int, duration: int) -> bytes:
    if data[0] == 1:
        offset += 8
        encoded = struct.pack(">Q", duration)
    elif data[0] == 0:
        encoded = struct.pack(">I", duration)
    else:
        raise ValueError("未知的 M4B 头版本")
    return data[:offset] + encoded + data[offset + len(encoded):]


def _movie(path: Path) -> tuple[int, int, bytes]:
    end = path.stat().st_size
    with path.open("rb") as file:
        while file.tell() < end:
            pos = file.tell()
            size, kind = struct.unpack(">I4s", file.read(8))
            if size == 1:
                size, = struct.unpack(">Q", file.read(8))
            if size < file.tell() - pos or pos + size > end:
                raise ValueError("M4B 顶层原子长度无效")
            if kind == b"moov":
                return pos, size, file.read(pos + size - file.tell())
            file.seek(pos + size)
    raise ValueError(f"M4B 缺少 moov 原子：{path}")


def _audio_sample_table(trak: bytes) -> bytes | None:
    media_atoms = dict(_atoms(dict(_atoms(trak))[b"mdia"]))
    if media_atoms[b"hdlr"][8:12] == b"soun":
        return dict(_atoms(media_atoms[b"minf"]))[b"stbl"]
    return None


def _clock(header: bytes) -> tuple[int, int]:
    if header[0] == 0:
        return struct.unpack_from(">II", header, 12)
    if header[0] == 1:
        return struct.unpack_from(">IQ", header, 20)
    raise ValueError("未知的 MP4 时间头版本")


def _playable_duration(path: Path, rate: int, skip: int, nominal: int, last: media.Packet) -> int:
    atoms = list(_atoms(_movie(path)[2]))
    tracks = [dict(_atoms(data)) for kind, data in atoms
              if kind == b"trak" and _audio_sample_table(data) is not None]
    if len(tracks) != 1:
        raise ValueError(f"原样集的音轨数量不一致：{path}")
    movie_rate, _ = _clock(dict(atoms)[b"mvhd"])
    source_rate, source_end = _clock(dict(_atoms(tracks[0][b"mdia"]))[b"mdhd"])
    edit = dict(_atoms(tracks[0].get(b"edts", b""))).get(b"elst", b"")
    if edit[:8] == struct.pack(">II", 0, 1) and len(edit) == 20:
        edit_length, edit_start, speed = struct.unpack_from(">IiI", edit, 8)
    elif edit[:8] == struct.pack(">II", 1 << 24, 1) and len(edit) == 28:
        edit_length, edit_start, speed = struct.unpack_from(">QqI", edit, 8)
    else:
        raise ValueError(f"无法核对原样集的单段 MP4 编辑：{path}")

    # The edit is quantized to the movie clock, while AAC stops at the physical sample table.
    end = last.pts + last.duration
    playable = end - skip
    if (not 0 < movie_rate < rate or source_rate != rate or source_end != end or playable <= 0
            or edit_start != skip or speed != 1 << 16
            or (nominal - playable) * movie_rate > rate
            or abs(nominal * movie_rate - edit_length * rate) * 2 > movie_rate):
        raise ValueError(f"原样集时长超出能由 MP4 时间粒度解释的范围：{path}")
    projected = media.packets(path)
    if (projected[0].pts != -skip or projected[0].skip_samples != skip
            or projected[-1].pts != last.pts - skip or projected[-1].duration != last.duration
            or projected[-1].pos != last.pos or projected[-1].size != last.size):
        raise ValueError(f"原样集编辑后的 AAC 包边界与物理时长不一致：{path}")
    return playable


def _sample_table(path: Path) -> dict[bytes, bytes]:
    tables = [table for kind, track in _atoms(_movie(path)[2])
              if kind == b"trak" and (table := _audio_sample_table(track)) is not None]
    if len(tables) != 1:
        raise ValueError(f"M4B 采样表须绑定一条音轨：{path}")
    return dict(_atoms(tables[0]))


def _table(count: int) -> bytes:
    return struct.pack(">II", 0, count)


def _switch_tables(path: Path, episodes: list[_Episode]) -> dict[bytes, bytes]:
    descriptions: dict[str, bytes] = {}
    indexes: dict[str, int] = {}
    for episode in episodes:
        asc = episode.row["extradata_hash"]
        if asc not in descriptions:
            probed = media.probe(episode.path)
            sample = _sample_table(episode.path)[b"stsd"]
            if (probed["extradata_hash"] != asc or _configuration(probed) != _configuration(episode.row)
                    or sample[:8] != _table(1) or sample[12:16] != b"mp4a" or sample[22:24] != b"\0\1"):
                raise ValueError(f"第 {episode.row['number']} 集缺少可用于切换的 AAC 采样描述")
            descriptions[asc] = sample[8:]
            indexes[asc] = len(descriptions)

    packets = media.packets(path, ignore_editlist=True)
    cursor = offset = 0
    chunks: list[tuple[int, int, int]] = []
    for episode in episodes:
        end = offset + episode.media_length
        start = cursor
        chunk_position = next_position = None
        index = indexes[episode.row["extradata_hash"]]
        chunk_count = 0
        while cursor < len(packets) and packets[cursor].pts < end:
            packet = packets[cursor]
            if packet.pos != next_position:
                if chunk_position is not None:
                    chunks.append((chunk_position, chunk_count, index))
                chunk_position, chunk_count = packet.pos, 0
            next_position = packet.pos + packet.size
            chunk_count += 1
            cursor += 1
        if (start == cursor or packets[start].pts != offset
                or packets[cursor - 1].pts + packets[cursor - 1].duration != end):
            raise ValueError(f"第 {episode.row['number']} 集没有连续、可定位的 AAC 样本区间")
        chunks.append((chunk_position, chunk_count, index))
        offset = end
    if cursor != len(packets):
        raise ValueError("M4B AAC 采样表包含意外的音频区间")

    return {
        b"stsd": _table(len(descriptions)) + b"".join(descriptions.values()),
        b"stsc": _table(len(chunks)) + b"".join(struct.pack(">III", i, count, index)
                                               for i, (_, count, index) in enumerate(chunks, 1)),
        b"co64": _table(len(chunks)) + b"".join(struct.pack(">Q", pos) for pos, _, _ in chunks),
    }


def _replace_sample_table(kind: bytes, data: bytes, tables: dict[bytes, bytes]) -> bytes:
    if kind == b"stbl":
        return b"".join(_atom(key, tables.get(key, value)) for key, value in _atoms(data)
                        if key not in (b"stco", b"co64")) + _atom(b"co64", tables[b"co64"])
    return b"".join(_atom(key, _replace_sample_table(key, value, tables)
                         if key in (b"mdia", b"minf", b"stbl") else value) for key, value in _atoms(data))


def _edit_entries(edits: list[tuple[int, int]]) -> bytes:
    entries = b"".join(struct.pack(">QqI", length, start, 1 << 16) for start, length in edits)
    return _atom(b"elst", struct.pack(">II", 1 << 24, len(edits)) + entries)


def _write_timeline(path: Path, edits: list[tuple[int, int]], tables: dict[bytes, bytes]) -> None:
    # A single FFmpeg audio track needs explicit edits and sample descriptions at splices.
    duration = sum(length for _, length in edits)
    edit_list = _atom(b"edts", _edit_entries(edits))
    pos, size, body = _movie(path)
    if pos + size != path.stat().st_size:
        raise ValueError("M4B 末尾缺少可安全更新的 moov 原子")

    movie = []
    audio_tracks = 0
    for kind, data in _atoms(body):
        if kind == b"mvhd":
            data = _set_duration(data, 16, duration)
        elif kind == b"trak":
            audio = _audio_sample_table(data) is not None
            track = list(_atoms(data))
            data = b"".join(_atom(key, _set_duration(value, 20, duration) if key == b"tkhd" else value)
                            for key, value in track)
            if audio:
                audio_tracks += 1
                if any(key == b"edts" for key, _ in track):
                    raise ValueError("待写入的 M4B 已有音轨编辑列表")
                if tables:
                    data = _replace_sample_table(b"trak", data, tables)
                data += edit_list
        movie.append(_atom(kind, data))
    if audio_tracks != 1:
        raise ValueError("M4B 编辑列表必须绑定一条音轨")
    with path.open("r+b") as file:
        file.seek(pos)
        file.write(_atom(b"moov", b"".join(movie)))
        file.truncate()


def _verify(
    path: Path, episodes: list[_Episode], tags: dict, cover: Path | None, rate: int,
    tables: dict[bytes, bytes], edits: list[tuple[int, int]] | None = None,
) -> dict:
    result = media.probe(path)
    source = episodes[0].row
    duration = sum(episode.presented_duration for episode in episodes)
    if any(result[key] != source.get(key) for key in (*_AAC_FIELDS, "extradata_hash")):
        raise ValueError("M4B 的 AAC 配置与输入集不一致")
    if tables:
        actual_tables = _sample_table(path)
        if any(actual_tables[key] != tables[key] for key in (b"stsd", b"stsc")):
            raise ValueError("M4B 的 AAC 配置切换表与各集不一致")
    if result["start_pts"] != 0 or result["duration_ts"] != duration:
        raise ValueError("M4B 的播放总时长与各集实际时长不一致")
    if edits is not None:
        movie = list(_atoms(_movie(path)[2]))
        audio_edits = [dict(_atoms(track)).get(b"edts") for kind, track in movie
                       if kind == b"trak" and _audio_sample_table(track) is not None]
        if _clock(dict(movie)[b"mvhd"]) != (rate, duration) or audio_edits != [_edit_entries(edits)]:
            raise ValueError("M4B 的成品时钟或音轨编辑数据与真实播放区间不一致")
    if any(result["tags"].get(key) != value for key, value in tags.items()):
        raise ValueError("M4B 的书籍标签与预期值不一致")
    image_streams = [stream for stream in result["streams"] if stream["codec_type"] == "video"]
    if len(image_streams) != int(cover is not None) or result["cover"] != (cover is not None):
        raise ValueError("M4B 的内嵌封面状态不一致")
    if cover is not None:
        embedded = media._run("ffmpeg", "-v", "error", "-nostdin", "-xerror", "-i", path,
                              "-map", "0:v:0", "-c:v", "copy", "-frames:v", "1", "-f", "image2pipe", "-")
        if embedded != cover.read_bytes():
            raise ValueError("M4B 的内嵌封面与原封面不一致")

    if len(result["chapters"]) != len(episodes):
        raise ValueError("M4B 章节数与集数不一致")
    chapters = []
    start = 0
    for episode, chapter in zip(episodes, result["chapters"], strict=True):
        end = start + episode.presented_duration
        tick = Fraction(chapter["time_base"])
        if (chapter["start"] * tick != Fraction(start, rate) or chapter["end"] * tick != Fraction(end, rate)
                or chapter.get("tags", {}).get("title") != episode.row["title"]):
            raise ValueError(f"第 {episode.row['number']} 集的 M4B 章节位置或标题不一致")
        chapters.append({"number": episode.row["number"], "title": episode.row["title"],
                         "start": start / rate, "end": end / rate})
        start = end

    digest = hashlib.sha256()
    packets = media.packets(path, ignore_editlist=True, allow_configuration_changes=bool(tables))
    packet_index = offset = 0
    previous_asc = source["extradata_hash"]
    aac_switches = []
    with path.open("rb") as merged:
        for episode in episodes:
            before = media.packets(episode.path, ignore_editlist=True)
            asc = episode.row["extradata_hash"]
            if asc != previous_asc:
                aac_switches.append(episode.row["number"])
            position = 0
            with episode.path.open("rb") as origin:
                for original in before:
                    if packet_index == len(packets):
                        raise ValueError("M4B 缺少应保留的 AAC 包")
                    actual = packets[packet_index]
                    origin.seek(original.pos)
                    merged.seek(actual.pos)
                    payload = merged.read(actual.size)
                    if (original.pts != position or actual.pts != offset + position
                            or original.duration != actual.duration or original.size != len(payload)
                            or actual.new_extradata != (position == 0 and asc != previous_asc)
                            or payload != origin.read(original.size)):
                        raise ValueError(f"第 {episode.row['number']} 集的第 {packet_index + 1} 个卷内 AAC 包不一致")
                    digest.update(payload)
                    packet_index += 1
                    position += original.duration
            if position != episode.media_length:
                raise ValueError(f"第 {episode.row['number']} 集的 AAC 包时长不一致")
            offset += episode.media_length
            previous_asc = asc
    if packet_index != len(packets):
        raise ValueError("M4B 含意外的 AAC 包")

    # The MOV demuxer can feed discarded AAC packets back to its decoder near edits.
    media._run("ffmpeg", "-v", "error", "-nostdin", "-xerror", "-err_detect", "explode",
               "-ignore_editlist", "1", "-i", path, "-map", "0:a:0", "-abort_on", "empty_output", "-f", "null", "-")
    projected_count = None
    if edits and len(edits) > 1:
        projected_count = int(media._run("ffprobe", "-v", "error", "-select_streams", "a:0", "-count_packets",
                                         "-show_entries", "stream=nb_read_packets", "-of", "default=nw=1:nk=1", path))
    return {
        "duration": start / rate,
        "size": result["size"],
        "chapters": chapters,
        "audio_sha256": digest.hexdigest(),
        "packet_count": packet_index,
        "ffmpeg_decode": {
            "mode": "ignore_editlist",
            "presented_packet_count": projected_count,
            "reason": "FFmpeg 默认编辑时间线重复读包"
            if projected_count is not None and projected_count > packet_index else None,
        },
        "aac_switches": aac_switches,
        "apple_preroll": [
            {"number": episode.row["number"], "sample_rate": rate, "samples": episode.preroll,
             "source_packet": 0, "source_sample": 0, "source_pcm_s32": [0, 0]}
            for episode in episodes if episode.preroll
        ],
        "timeline_adjustments": [
            {"number": episode.row["number"], "sample_rate": rate,
             "declared_samples": episode.row["duration_ts"], "playable_samples": episode.duration,
             "difference_samples": episode.row["duration_ts"] - episode.duration}
            for episode in episodes if episode.duration != episode.row["duration_ts"]
        ],
        "validation": dict.fromkeys(("chapters", "duration", "aac_config", "packet_bytes", "decoded",
                                     "metadata", "cover"), True),
    }


def merge(
    rows: list[dict], output: Path, book: str, author: str, volume: int, total: int,
    cover: Path | None, narrator: str | None,
) -> dict:
    """Stream-copy a volume and verify it before publishing the file."""
    if not rows or not 1 <= volume <= total:
        raise ValueError("M4B 分卷须有输入章节和有效的卷号")
    rows = _ordered(rows)
    first = rows[0]
    rate = first["sample_rate"]
    if (first["codec"] != "aac" or not first["extradata_hash"] or rate <= 0
            or Fraction(first["time_base"]) != Fraction(1, rate)
            or any(not row.get("extradata_hash") or _configuration(row) != _configuration(first) for row in rows[1:])):
        raise ValueError("同一 M4B 卷须使用兼容的 AAC 配置和一致的采样时基")
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    cover = cover.resolve(strict=True) if cover is not None else None
    episodes = _prepare_episodes(rows, rate)
    tags = {"title": f"{book} 第{volume:02d}卷", "album": book, "genre": "有声小说", "media_type": "2",
            "disc": f"{volume}/{total}"}
    if author:
        tags.update(artist=author, album_artist=author)
    if narrator:
        tags.update(composer=narrator, comment=f"演播：{narrator}")

    with TemporaryDirectory(prefix=".m4b-", dir=output.parent) as directory:
        work = Path(directory)
        sources = work / "episodes"
        sources.mkdir()
        concat = work / "episodes.ffconcat"
        metadata = work / "chapters.ffmetadata"
        metadata.write_text(_ffmetadata(episodes, rate), encoding="utf-8")

        lines = ["ffconcat version 1.0"]
        edits = []
        offset = 0
        previous = None
        for index, episode in enumerate(episodes):
            local = sources / f"{index:06d}.m4a"
            local.symlink_to(episode.path)
            begin = round(Fraction(offset * 1000000, rate))
            visible = offset + episode.skip
            asc = episode.row["extradata_hash"]
            if episode.preroll:
                edits.append((offset, episode.preroll))
            if (previous is not None and not previous.skip and previous.duration == previous.row["duration_ts"]
                    and edits[-1][0] + edits[-1][1] == visible and asc == previous.row["extradata_hash"]):
                start, length = edits[-1]
                edits[-1] = (start, length + episode.duration)
            else:
                edits.append((visible, episode.duration))
            offset += episode.media_length
            previous = episode
            end = round(Fraction(offset * 1000000, rate))
            lines.extend((f"file 'episodes/{local.name}'", "option ignore_editlist 1", f"duration {end - begin}us"))
        concat.write_text("\n".join(lines) + "\n", encoding="ascii")

        needs_edits = edits != [(0, offset)]
        switches = len({episode.row["extradata_hash"] for episode in episodes}) > 1
        muxed = work / "volume.m4b"
        inputs = ("-protocol_whitelist", "file", "-f", "concat", "-safe", "0", "-i", concat)
        common = ("-f", "ffmetadata", "-i", metadata)
        cover_args = () if cover is None else ("-i", cover)
        cover_map = () if cover is None else ("-map", "2:v:0", "-disposition:v:0", "attached_pic")
        tag_args = tuple(arg for key, value in tags.items() for arg in ("-metadata", f"{key}={value}"))
        movflags = "+disable_chpl" if needs_edits else "+disable_chpl+faststart"
        output_args = ("-map", "0:a:0", *cover_map, "-map_metadata", "1", "-map_chapters", "1", "-c", "copy",
                       *tag_args, "-f", "ipod", "-brand", "M4B ", "-movie_timescale", str(rate),
                       "-use_editlist", str(int(not needs_edits)),
                       "-movflags", movflags, muxed)

        tool = shutil.which("m4b-tool") if not needs_edits else None
        fallback = ""
        if tool:
            merged = work / "m4b-tool.m4b"
            try:
                completed = subprocess.run((tool, "merge", "--no-conversion", "--skip-cover", "--no-interaction",
                                            f"--output-file={merged}", sources), stdin=subprocess.DEVNULL,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
                if not merged.is_file():
                    raise ValueError(completed.stdout.decode(errors="replace")[-1000:])
                media._run("ffmpeg", "-v", "error", "-nostdin", "-xerror", "-n", "-i", merged,
                           *common, *cover_args, *output_args)
                report = _verify(muxed, episodes, tags, cover, rate, {})
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                fallback = str(error)
                muxed.unlink(missing_ok=True)
            else:
                os.link(muxed, output)
                return {**report, "path": str(output), "merge_tool": "m4b-tool --no-conversion + FFmpeg"}

        media._run("ffmpeg", "-v", "error", "-nostdin", "-xerror", "-n", *inputs,
                   *common, *cover_args, *output_args)
        tables = _switch_tables(muxed, episodes) if switches else {}
        if needs_edits:
            _write_timeline(muxed, edits, tables)
            if shutil.which("qt-faststart"):
                fast = work / "front-index.m4b"
                media._run("qt-faststart", muxed, fast)
                muxed = fast
        report = _verify(muxed, episodes, tags, cover, rate, tables, edits if needs_edits else None)
        os.link(muxed, output)
        report.update(path=str(output), merge_tool="FFmpeg", merge_fallback=fallback or None)
        return report

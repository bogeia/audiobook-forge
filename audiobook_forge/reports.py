"""Write inspection and delivery reports from verified stage receipts."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def _publish(out: Path, relative: str, emit):
    path = out / relative
    if not path.parent.resolve().is_relative_to(out):
        raise ValueError(f"报告目录超出指定输出目录：{path.parent}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".report-", dir=path.parent) as directory:
        pending = Path(directory) / path.name
        with pending.open("w", encoding="utf-8", newline="") as handle:
            emit(handle)
        pending.replace(path)


def _cell(value):
    if value is None or value == "":
        return "—"
    return str(value).replace("\n", " ").replace("\r", " ").replace("|", r"\|")


def _table(columns, rows):
    yield "| " + " | ".join(columns) + " |"
    yield "| " + " | ".join("---" for _ in columns) + " |"
    for row in rows:
        yield "| " + " | ".join(map(_cell, row)) + " |"


def _duration(seconds):
    if seconds is None:
        return "未记录"
    minutes, millis = divmod(round(seconds * 1000), 60_000)
    hours, minutes = divmod(minutes, 60)
    seconds, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def _total(rows, key):
    values = [row.get(key) for row in rows]
    return sum(values) if all(value is not None for value in values) else None


def _size(size):
    return f"{size:,} 字节" if size is not None else "未记录"


def _reasons(row):
    return " / ".join(filter(None, (
        row.get("preserve_reason"),
        f"片头 {row['head_reason']}" if row.get("head_reason") else "",
        f"片尾 {row['tail_reason']}" if row.get("tail_reason") else "",
    )))


def _approved(row, side):
    key = f"detected_{side}"
    return bool(row[key]) if key in row else row.get(f"{side}_reason") == ""


def _encode(row, source=False):
    prefix = "source_" if source else ""
    parts = [row.get(prefix + name) for name in ("codec", "profile")]
    sample_rate = row.get(prefix + "sample_rate")
    channels = row.get(prefix + "channels")
    bitrate = row.get(prefix + "bitrate")
    if sample_rate:
        parts.append(f"{sample_rate} Hz")
    if channels:
        parts.append(f"{channels} 声道")
    if bitrate:
        parts.append(f"{bitrate / 1000:.1f} kb/s")
    return " · ".join(str(part) for part in parts if part)


def _confidence(row, side):
    score = row.get(f"{side}_score")
    if score is None:
        return ""
    template = row.get(f"{side}_template")
    pause = row.get(f"{side}_pause_frames")
    text = f"{score:.4f}"
    if template is not None:
        text += f" / {template:04d} 集"
    if pause is not None:
        text += f" / {pause * 10} ms 静段"
    return text


def _episodes(rows, detected_only):
    columns = ("集号", "标题", "原始时长", "片头秒", "片尾秒", "头 NCC / 模板 / 静段",
               "尾 NCC / 模板 / 静段", "音源编码", "异常或保留原因", "音源路径")
    if not detected_only:
        columns += ("裁后时长", "裁后编码", "输出验证", "AAC SHA-256", "裁后路径")

    def receipt(row):
        cells = (
            f"{row['number']:04d}", row.get("title"), _duration(row.get("source_duration")),
            f"{row.get('head', 0):.3f}", f"{row.get('tail', 0):.3f}",
            _confidence(row, "head"), _confidence(row, "tail"), _encode(row, source=True),
            _reasons(row), row.get("source_path"),
        )
        if detected_only:
            return cells
        verified = "未记录"
        if row.get("verified") is True:
            verified = "AAC 包与音源一致，完整解码通过"
            if row.get("container_sha256") and not row.get("head") and not row.get("tail"):
                verified = "整集容器按字节保留，完整解码通过"
        return cells + (_duration(row.get("duration")), _encode(row), verified,
                        row.get("audio_sha256"), row.get("path"))

    return _table(columns, map(receipt, rows))


def _training(data):
    if not data.get("samples"):
        return
    yield ""
    yield "## 检测样本"
    yield ""
    yield "、".join(f"{number:04d}" for number in data["samples"])
    training = data.get("training", {})
    for side, label in (("head", "片头"), ("tail", "片尾")):
        calibration = training.get(side, {})
        if "threshold" in calibration:
            yield f"- {label}锚点 NCC 阈值 {calibration['threshold']:.4f}，跨集匹配对数 {calibration['cross_sample_pair_count']}"
    if training.get("decode_errors"):
        yield "- 样本解码异常见结果清单的 `training.decode_errors`。"


def _chapter_count(volume):
    chapters = volume.get("chapters", [])
    return volume.get("chapter_count", len(chapters))


def _volume_verified(volume):
    checks = volume.get("validation", {})
    required = ("chapters", "duration", "aac_config", "packet_bytes", "decoded", "metadata", "cover")
    return all(checks.get(key) is True for key in required)


def _seam_adjustments(rows):
    adjustments = [(row, change) for row in rows if row.get("verified") is True
                   for change in row.get("seam_adjustments", [])
                   if row.get("packet_start") == change["packet_start_after"]]
    if adjustments:
        yield ""
        yield "## AAC 接缝复核"
        yield ""
    for row, change in adjustments:
        yield (f"- {change['previous_episode']:04d} → {row['number']:04d} 集的相邻短片复测。"
               f"片头切点从 {change['actual_before']:.6f} 秒移到 {change['actual_after']:.6f} 秒，"
               f"首包索引从 {change['packet_start_before']} 移到 {change['packet_start_after']}，"
               f"多保留 {change['packets_retained']} 个原始 AAC 包。"
               f"切点位于 {change['quiet_start']:.3f}–{change['quiet_end']:.3f} 秒的已确认静段。"
               f"初测记录 `{_cell(change['failure'])}`，复测记录 `{_cell(change['retest'])}`。")


def _body(out, stage, data, rows):
    detected_only = stage == "detect"
    volumes = data.get("volumes", [])
    label = {"preview": "试听", "detect": "检测", "trim": "裁切", "merge": "加工"}[stage]
    yield f"# {data.get('book', '')}{label}报告"
    yield ""
    yield f"音源目录 `{data.get('input', '未记录')}`"
    yield ""
    yield f"输出目录 `{out}`"
    if data.get("dry_run"):
        yield ""
        yield "本次仅检测，剪量列为可执行的建议值。"
    yield ""
    yield "## 统计"
    yield ""
    if stage == "merge":
        yield f"- 作者 {_cell(data.get('author'))}，播讲 {_cell(data.get('narrator'))}"
    recommended = "建议裁切" if detected_only else "已裁切"
    cut = sum(bool(row.get("head") or row.get("tail")) for row in rows)
    recognized_head = sum(_approved(row, "head") for row in rows)
    recognized_tail = sum(_approved(row, "tail") for row in rows)
    exceptions = sum(bool(_reasons(row)) for row in rows)
    yield f"- 音源 {len(rows)} 集，识别片头 {recognized_head} 集，识别片尾 {recognized_tail} 集，{recommended} {cut} 集，异常保留 {exceptions} 集"
    head = sum(row.get("head", 0) for row in rows)
    tail = sum(row.get("tail", 0) for row in rows)
    yield f"- {recommended}合计 {head + tail:.3f} 秒，片头 {head:.3f} 秒，片尾 {tail:.3f} 秒"
    original_duration = _duration(_total(rows, "source_duration"))
    original_size = _size(_total(rows, "source_size"))
    yield f"- 原始总时长 {original_duration}，原始总大小 {original_size}"
    if not detected_only:
        verified = sum(row.get("verified") is True and bool(row.get("audio_sha256")) for row in rows)
        yield f"- 裁后总时长 {_duration(_total(rows, 'duration'))}，裁后总大小 {_size(_total(rows, 'size'))}"
        yield f"- 裁后 AAC 包与完整解码验证 {verified}/{len(rows)} 集"
        profile_changes = sum(
            bool(row.get("source_profile") and row.get("profile") and row["source_profile"] != row["profile"]
                 and row.get("source_extradata_hash") and row["source_extradata_hash"] == row.get("extradata_hash")
                 and row.get("verified") is True and row.get("audio_sha256")) for row in rows
        )
        if profile_changes:
            yield f"- {profile_changes} 集的 `ffprobe` profile 显示有变化，AAC AudioSpecificConfig SHA-256 与保留包的逐包验证均已通过。"
    if volumes:
        chapters = sum(_chapter_count(volume) for volume in volumes)
        yield (f"- M4B 共 {len(volumes)} 卷，{chapters} 章，成品总时长 {_duration(_total(volumes, 'duration'))}，"
               f"总大小 {_size(_total(volumes, 'size'))}")
        yield f"- M4B 的章节、时长、AAC、解码、元数据和封面检查通过 {sum(map(_volume_verified, volumes))}/{len(volumes)} 个"
        physical = [volume for volume in volumes
                    if volume.get("ffmpeg_decode", {}).get("mode") == "ignore_editlist" and _volume_verified(volume)]
        if physical:
            yield f"- {len(physical)} 卷的每个物理 AAC 包均与输入逐字节核对，并通过 FFmpeg 物理时间线全解码。"
        replayed = sum(bool(volume["ffmpeg_decode"].get("reason")) for volume in physical)
        if replayed:
            yield (f"- {replayed} 卷在 FFmpeg 默认读取编辑列表时出现回读，可能产生 AAC 参数立体声（PS）警告。"
                   "下文分别列出物理包数和默认读取数。Apple 实际播放时间轴由 AVFoundation 另行验收。")
        adjustments = [item for volume in volumes for item in volume.get("timeline_adjustments", [])]
        if adjustments:
            samples = sum(item["difference_samples"] for item in adjustments)
            yield (f"- {len(adjustments)} 个原样集的容器时长因电影时钟取整，合计多记 {samples} 个采样。"
                   "M4B 以物理音轨末点计算真实章长，保留原编辑起点和全部 AAC 包。")
        preroll = [item for volume in volumes for item in volume.get("apple_preroll", [])]
        if preroll:
            samples = sum(item["samples"] for item in preroll)
            yield (f"- {len(preroll)} 处 AAC 配置切换后的原样集各呈现源首包中已验证双声道为零的首采样，"
                   f"供 Apple 解码器初始化，共 {samples} 个原始采样。")
        if stage == "merge":
            yield f"- 章节覆盖 {chapters}/{len(rows)} 集。"
            yield "- M4B 按集号顺序分卷，每集对应一章。分卷依据为 AAC 配置兼容性、每卷集数和目标时长。"
    if volumes:
        yield ""
        yield "## M4B 文件"
        yield ""
        yield from _table(("卷", "时长", "章节", "大小", "验证", "AAC SHA-256", "封装", "路径"), (
            (volume.get("volume"), _duration(volume.get("duration")), _chapter_count(volume),
             _size(volume.get("size")), "通过" if _volume_verified(volume) else "缺少通过记录",
             volume.get("audio_sha256"), volume.get("merge_tool"), volume.get("path")) for volume in volumes
        ))
        for volume in volumes:
            if volume.get("aac_switches"):
                yield ""
                switches = "、".join(f"{number:04d}" for number in volume["aac_switches"])
                yield f"第 {volume['volume']} 卷在 {switches} 集切换至相应的原始 AAC 配置。"
            if volume.get("merge_fallback"):
                yield ""
                yield f"第 {volume['volume']} 卷切换封装方法的原因为 {_cell(volume['merge_fallback'])}。"
            decode = volume.get("ffmpeg_decode", {})
            if decode.get("reason") and _volume_verified(volume):
                yield ""
                yield (f"第 {volume['volume']} 卷验证 {volume['packet_count']:,} 个物理 AAC 包。FFmpeg 默认编辑时间线"
                       f"读取 {decode['presented_packet_count']:,} 个包，包含编辑点附近的回读。")
            if volume.get("timeline_adjustments"):
                yield ""
                corrections = volume["timeline_adjustments"]
                detail = "、".join(f"{item['number']:04d} 集修正 {item['difference_samples']} 个" for item in corrections)
                count = sum(item["difference_samples"] for item in corrections)
                yield f"第 {volume['volume']} 卷对名义章长合计修正 {count} 个采样（{detail}）。"
            if volume.get("apple_preroll"):
                yield ""
                priming = volume["apple_preroll"]
                numbers = "、".join(f"{item['number']:04d}" for item in priming)
                samples = sum(item["samples"] for item in priming)
                yield f"第 {volume['volume']} 卷在 {numbers} 集合计呈现 {samples} 个源首包中的静音预滚采样。"
    if stage == "merge":
        project = Path(__file__).resolve().parent.parent
        yield ""
        yield "## 清单与项目工具"
        yield ""
        yield (f"- 项目目录 `{project}`。"
               f"[加工工具](<{project / 'forge.py'}>) [Apple 验收工具](<{project / 'verify_apple.swift'}>) "
               f"[README](<{project / 'README.md'}>)")
        yield "- [异常清单](exceptions.csv)"
        for filename, label in (("SHA256SUMS.txt", "成品 SHA-256 校验值"),
                                ("apple-seeks.txt", "Apple 章节跳转验收"),
                                ("apple-validation.txt", "原生解码记录")):
            artifact = out / "reports" / filename
            if artifact.is_file() and artifact.stat().st_size:
                yield f"- [{label}]({filename})"
        for manifest in sorted((out / "manifests").glob("*.json")):
            if manifest.is_file():
                yield f"- [{manifest.name}](<../manifests/{manifest.name}>)"
    yield from _training(data)
    yield from _seam_adjustments(rows)
    yield ""
    yield "## 逐集记录"
    yield ""
    yield from _episodes(rows, detected_only)


def write(out: Path, stage: str, data: dict):
    """Publish stage reports atomically under the requested output directory."""
    out = Path(out).resolve()
    paths = {
        "preview": "preview/preview-report.md",
        "detect": "reports/detection-dry-run-report.md" if data.get("dry_run") else "reports/detection-report.md",
        "trim": "reports/trim-report.md",
        "merge": "reports/processing-report.md",
    }
    episodes = data.get("episodes")
    if episodes is None and stage == "merge":
        manifest = out / "manifests" / "trim-results.json"
        episodes = json.loads(manifest.read_text(encoding="utf-8"))["episodes"]
    rows = sorted(episodes, key=lambda row: row["number"])
    _publish(out, paths[stage], lambda file: file.write("\n".join(_body(out, stage, data, rows)) + "\n"))

    if stage in {"trim", "merge"}:
        def exceptions(file):
            writer = csv.writer(file)
            writer.writerow(("集号", "标题", "保留原因", "片头原因", "片尾原因", "片头NCC", "片尾NCC",
                             "音源路径", "输出路径"))
            for row in rows:
                if _reasons(row):
                    writer.writerow((row["number"], row.get("title"), row.get("preserve_reason"),
                                     row.get("head_reason"), row.get("tail_reason"), row.get("head_score"),
                                     row.get("tail_score"), row.get("source_path"), row.get("path")))
        _publish(out, "reports/exceptions.csv", exceptions)

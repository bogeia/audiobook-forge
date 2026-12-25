"""Run the read-only source audit, audition, and audiobook packaging stages."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import Lock

from audiobook_forge import media


def _read(path: Path, *, optional: bool = False) -> dict:
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, json.JSONDecodeError):
        if not optional:
            raise
        return {}


@contextmanager
def _publish(output: Path, root: Path):
    if not output.parent.resolve().is_relative_to(root):
        raise ValueError(f"输出目录超出指定工作区：{output.parent}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".forge-", dir=output.parent) as directory:
        pending = Path(directory) / output.name
        yield pending
        pending.replace(output)


def _save(path: Path, data: dict, root: Path) -> None:
    with _publish(path, root) as pending:
        pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _signature(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _fingerprint(path: Path) -> dict:
    with path.open("rb") as file:
        before = os.fstat(file.fileno())
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f"读取时文件发生变化：{path}")
    return {"size": after.st_size, "mtime_ns": after.st_mtime_ns, "sha256": digest}


def _discover(directory: Path, output: Path | None = None) -> tuple[dict[int, Path], dict]:
    candidates = {}
    invalid = []
    for path in directory.rglob("*"):
        if path.suffix.casefold() != ".m4a" or not path.is_file():
            continue
        resolved = path.resolve(strict=True)
        if output is not None and resolved.is_relative_to(output):
            raise ValueError(f"音源文件指向输出目录：{path}")
        prefix = re.match(r"^(?:第\s*)?([0-9]+)", path.stem)
        if not prefix or (number := int(prefix[1])) < 1:
            invalid.append(str(path))
            continue
        candidates.setdefault(number, []).append(resolved)
    sources = {number: candidates[number][0] for number in sorted(candidates)}
    duplicates = [
        {"number": number, "paths": sorted(map(str, candidates[number]))}
        for number in sources if len(candidates[number]) > 1
    ]
    gaps = [[left + 1, right - 1] for left, right in zip([0, *sources], sources) if right - left > 1]
    missing_count = sum(end - start + 1 for start, end in gaps)
    return sources, {
        "input": str(directory), "count": len(sources),
        "missing": [number for start, end in gaps for number in range(start, end + 1)]
        if missing_count <= 4096 else [],
        "missing_ranges": gaps,
        "duplicates": duplicates, "invalid": sorted(invalid),
    }


def _retry(action, item, label: str, exceptions=(OSError, ValueError, KeyError)):
    for attempt in range(1, 4):
        try:
            return action(item)
        except exceptions as error:
            logging.warning("%s %s 第 %d 次失败：%s", label, item, attempt, error)
            if attempt == 3:
                raise


def _parallel(action, items, jobs: int, label: str, every: int = 25, *, finish_all: bool = False) -> list:
    total = len(items)
    finished = 0
    lock = Lock()

    def work(item):
        nonlocal finished
        try:
            if finish_all:
                return _retry(action, item, label, Exception)
            return _retry(action, item, label)
        finally:
            with lock:
                finished += 1
                if finished % every == 0 or finished == total:
                    logging.info("%s进度 %d/%d", label, finished, total)

    logging.info("%s开始，共 %d 项，最大并发 %d", label, total, min(total, jobs))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        if not finish_all:
            return list(pool.map(work, items))
        pending = [(item, pool.submit(work, item)) for item in items]
        results, failures = [], []
        for item, future in pending:
            try:
                results.append(future.result())
            except Exception as error:
                failures.append(f"第 {item:02d} 卷（{error}）")
    if failures:
        raise RuntimeError(f"{len(results)}/{total} 卷通过，失败卷：{'；'.join(failures)}")
    return results


def _scan_record(args, number: int, path: Path) -> dict:
    cache = args.output / ".cache" / "scan" / f"{number:04d}.json"
    fingerprint = _fingerprint(path)
    cached = _read(cache, optional=True)
    if (cached.get("path") == str(path) and cached.get("number") == number
            and cached.get("decoded") is True and cached.get("sha256") == fingerprint["sha256"]):
        if cached.get("mtime_ns") != fingerprint["mtime_ns"]:
            cached.update(fingerprint)
            _save(cache, cached, args.output)
        return cached
    row = media.inspect_source(path, number)
    stat = path.stat()
    if stat.st_size != fingerprint["size"] or stat.st_mtime_ns != fingerprint["mtime_ns"]:
        raise ValueError(f"解码期间音源发生变化：{path}")
    row.update(fingerprint, decoded=True)
    _save(cache, row, args.output)
    return row


def _scan(args, sources: dict[int, Path], inventory: dict) -> list[dict]:
    rows = _parallel(lambda number: _scan_record(args, number, sources[number]), sources, args.jobs, "扫描")
    _save(args.output / "manifests" / "manifest.json", {**inventory, "episodes": rows}, args.output)
    return rows


def _sample_numbers(sources: dict[int, Path], rows: list[dict], extra: set[int]) -> list[int]:
    numbers = list(sources)
    missing = extra.difference(sources)
    if missing:
        raise ValueError(f"指定的样本集不存在：{sorted(missing)}")
    if len(numbers) <= 10:
        return numbers
    selected = set(numbers[:2]) | extra
    selected.update(numbers[round(i * (len(numbers) - 1) / 7)] for i in range(8))
    observed = set()
    config = ("codec", "profile", "extradata_hash", "sample_rate", "channels")
    for left, right in zip(rows, rows[1:]):
        pair = tuple(tuple(row.get(key) for key in config) for row in (left, right))
        if right["number"] == left["number"] + 1 and pair[0] != pair[1] and pair not in observed:
            observed.add(pair)
            selected.update((left["number"], right["number"]))
    # 优先保留原有样本，补足时再从十个等距位置中选取。
    for i in range(1, 9):
        if len(selected) >= 10:
            break
        selected.add(numbers[round(i * (len(numbers) - 1) / 9)])
    return sorted(selected)


def _decision(source: dict, result: dict) -> dict:
    head, tail = (float(result[key]) for key in ("head", "tail"))
    if not all(math.isfinite(x) and x >= 0 for x in (head, tail)):
        raise ValueError(f"第 {source['number']} 集裁切建议无效")
    decision = {
        **result, "number": source["number"], "title": source["title"],
        "source_path": source["path"], "source_sha256": source["sha256"],
        "source_duration": source["duration"], "source_profile": source["profile"],
        "source_size": source["size"], "source_codec": source["codec"],
        "source_bitrate": source["bitrate"], "source_sample_rate": source["sample_rate"],
        "source_channels": source["channels"], "source_extradata_hash": source["extradata_hash"],
        "head": head, "tail": tail, "detected_head": head, "detected_tail": tail,
    }
    if not head or not tail:
        decision.update(head=0.0, tail=0.0, preserve_reason="至少一侧缺少可信裁切位置，整集保留")
    return decision


def _detect(args, samples: list[dict], rows: list[dict], preview: bool) -> dict:
    from audiobook_forge import detect

    settings = {"head": 45.0 if args.head is None else args.head,
                "tail": 25.0 if args.tail is None else args.tail, "threshold": args.threshold}
    model, summary = detect.train(samples, **settings)
    run_key = _signature([settings, _fingerprint(Path(detect.__file__))["sha256"],
                          [(row["number"], row["sha256"]) for row in samples]])

    def analyze(number):
        row = by_number[number]
        cache = args.output / ".cache" / ("preview-detect" if preview else "detect") / f"{number:04d}.json"
        key = _signature([run_key, row["path"], row["sha256"]])
        old = _read(cache, optional=True)
        if old.get("key") == key:
            return old["row"]
        decision = _decision(row, detect.analyze(row, model))
        _save(cache, {"key": key, "row": decision}, args.output)
        return decision

    by_number = {row["number"]: row for row in rows}
    episodes = _parallel(analyze, by_number, args.jobs, "试听检测" if preview else "检测")
    return {
        "input": str(args.input), "book": args.book, "settings": settings, "key": run_key,
        "samples": [row["number"] for row in samples], "training": summary, "episodes": episodes,
    }


def _file_receipt(cache: Path, target: Path, key: str) -> dict | None:
    old = _read(cache, optional=True)
    if (old.get("key") == key and old["row"]["path"] == str(target)
            and target.is_file() and not target.is_symlink()
            and _fingerprint(target)["sha256"] == old["row"]["output_sha256"]):
        return old["row"]
    return None


def _trim(args, rows: list[dict], decisions: dict, preview: bool) -> list[dict]:
    source_by_number = {row["number"]: row for row in rows}
    decision_by_number = {row["number"]: row for row in decisions["episodes"]}
    if source_by_number.keys() != decision_by_number.keys():
        raise ValueError("扫描清单与检测清单的集号不同，请重新检测")
    media_key = _fingerprint(Path(media.__file__))["sha256"]
    subdir = "preview" if preview else "trimmed"

    def cut(number):
        source = source_by_number[number]
        decision = decision_by_number[number]
        if (source["path"] != decision["source_path"] or source["sha256"] != decision["source_sha256"]):
            raise ValueError(f"第 {number} 集音源发生变化，请重新检测")
        head, tail = decision["head"], decision["tail"]
        key = _signature([media_key, decisions["key"], decision["source_path"], source["sha256"], head, tail])
        target = args.output / subdir / f"{number:04d}.m4a"
        cache = args.output / ".cache" / subdir / f"{number:04d}.json"
        row = _file_receipt(cache, target, key)
        if row is not None:
            return row
        audition = args.output / "preview" / target.name
        previous = None if preview else _file_receipt(
            args.output / ".cache" / "preview" / cache.name, audition, key,
        )
        with _publish(target, args.output) as pending:
            if previous is None:
                trimmed = media.trim(source, pending, head, tail)
            else:
                shutil.copyfile(audition, pending)
                trimmed = previous
            output_sha256 = _fingerprint(pending)["sha256"]
            if previous is not None and output_sha256 != previous["output_sha256"]:
                raise ValueError(f"第 {number} 集试听文件复制时发生变化")
        trimmed["format"]["filename"] = str(target)
        row = {**decision, **trimmed, "path": str(target), "requested_head": head,
               "requested_tail": tail, "output_sha256": output_sha256, "verified": True}
        _save(cache, {"key": key, "row": row}, args.output)
        return row

    return _parallel(cut, source_by_number, args.jobs, "试听裁切" if preview else "裁切")


def _cover(args, rows: list[dict]) -> Path | None:
    for row in rows:
        cover = next((stream for stream in row["streams"] if stream["codec_name"] == "mjpeg"
                      and stream.get("disposition", {}).get("attached_pic")), None)
        if cover is None:
            continue
        payload = media._run(
            "ffmpeg", "-v", "error", "-nostdin", "-xerror", "-i", row["path"],
            "-map", f"0:{cover['index']}", "-frames:v", "1", "-c:v", "copy", "-f", "image2pipe", "-",
        )
        if not payload.startswith(b"\xff\xd8"):
            raise ValueError(f"内嵌 JPEG 封面无效：{row['path']}")
        final = args.output / "manifests" / "cover.jpg"
        if not final.is_file() or final.is_symlink() or final.read_bytes() != payload:
            with _publish(final, args.output) as pending:
                pending.write_bytes(payload)
        return final
    return None


def _bundle(args, groups: list[list[dict]], cover: Path | None, *, preview: bool) -> list[dict]:
    from audiobook_forge import volumes

    cover_hash = _fingerprint(cover)["sha256"] if cover else None
    implementation = _fingerprint(Path(volumes.__file__))["sha256"]
    def bundle(index):
        group = groups[index - 1]
        subdir = "preview" if preview else "m4b"
        book = f"{args.book}-试听" if preview else args.book
        name = f"{book}.m4b" if preview else f"{book}-第{index:02d}卷.m4b"
        target = args.output / subdir / name
        key = _signature([implementation, book, args.author, args.narrator, index, len(groups), cover_hash,
                          args.min_count, args.max_count, args.hours,
                          [(row["number"], row["title"], row["output_sha256"]) for row in group]])
        cache = args.output / ".cache" / subdir / f"volume-{index:02d}.json"
        receipt = _file_receipt(cache, target, key)
        if receipt is None:
            with _publish(target, args.output) as pending:
                receipt = volumes.merge(group, pending, book=book, author=args.author, volume=index,
                                        total=len(groups), cover=cover, narrator=args.narrator)
                output_sha256 = _fingerprint(pending)["sha256"]
            receipt.update(path=str(target), volume=index, total=len(groups), output_sha256=output_sha256)
            _save(cache, {"key": key, "row": receipt}, args.output)
        logging.info("卷 %02d/%02d 集号 %d–%d，已验证 %d 章，%.3f 秒，%s",
                     index, len(groups), group[0]["number"], group[-1]["number"], len(receipt["chapters"]),
                     receipt["duration"], target)
        return receipt

    jobs = min(args.jobs, 2 if preview else 4)
    return _parallel(bundle, range(1, len(groups) + 1), jobs, "试听连卷" if preview else "分卷",
                     every=1, finish_all=not preview)


def _known(args, sources: dict[int, Path]) -> list[dict]:
    manifest = _read(args.output / "manifests" / "manifest.json", optional=True)
    if manifest.get("input") == str(args.input):
        return [row for row in manifest["episodes"] if str(sources.get(row["number"])) == row["path"]]
    return [
        row for number, path in sources.items()
        if (row := _read(args.output / ".cache" / "scan" / f"{number:04d}.json", optional=True))
        and row.get("path") == str(path)
    ]


def _existing_decisions(args) -> dict:
    path = args.decisions or (args.output / "manifests" / "detect-results.json")
    decisions = _read(path)
    if decisions["input"] != str(args.input):
        raise ValueError("检测清单来自其他音源目录")
    if any(getattr(args, option) is not None and getattr(args, option) != decisions["settings"][option]
           for option in ("head", "tail", "threshold")):
        raise ValueError("检测参数已变化，请用相同参数重新检测")
    if not args.samples.issubset(decisions["samples"]):
        raise ValueError("检测样本已变化，请用相同样本重新检测")
    return decisions


def _verified_trim(args, sources: dict[int, Path], trimmed: dict) -> None:
    rows = {row["number"]: row for row in trimmed["episodes"]}
    if (trimmed["input"] != str(args.input) or len(rows) != len(trimmed["episodes"])
            or rows.keys() != sources.keys()):
        raise ValueError("裁切清单与当前音源集号或目录不一致")

    def verify(number):
        row = rows[number]
        path = args.output / "trimmed" / f"{number:04d}.m4a"
        if (row.get("verified") is not True or row.get("path") != str(path)
                or row["source_path"] != str(sources[number]) or path.is_symlink()
                or not path.resolve().is_relative_to(args.output)
                or _fingerprint(path)["sha256"] != row["output_sha256"]
                or _fingerprint(sources[number])["sha256"] != row["source_sha256"]):
            raise ValueError(f"第 {number} 集的音源或裁切文件不再匹配验证记录")

    _parallel(verify, rows, args.jobs, "验证裁切清单")


def _run_stage(args, sources: dict[int, Path], inventory: dict) -> dict:
    manifest_dir = args.output / "manifests"
    if args.stage == "scan":
        if args.dry_run:
            return inventory
        return {**inventory, "episodes": _scan(args, sources, inventory)}

    if args.stage in {"preview", "detect"}:
        preview = args.stage == "preview"
        known = _known(args, sources)
        numbers = _sample_numbers(sources, known, args.samples)
        if preview and args.dry_run:
            return {**inventory, "samples": numbers}
        if preview:
            rows = _parallel(lambda number: _scan_record(args, number, sources[number]), numbers, args.jobs, "试听扫描")
            samples = rows
        else:
            if args.dry_run:
                rows = _parallel(lambda number: _scan_record(args, number, sources[number]),
                                 sources, args.jobs, "检测扫描")
            else:
                rows = _scan(args, sources, inventory)
            selected = set(_sample_numbers(sources, rows, args.samples))
            samples = [row for row in rows if row["number"] in selected]
        data = _detect(args, samples, rows, preview)
        if preview:
            data["episodes"] = _trim(args, rows, data, preview=True)
            target = args.output / "preview" / "preview-results.json"
            selected = data["episodes"]
            group = next((
                [left, right] for left, right in zip(selected, selected[1:])
                if right["number"] == left["number"] + 1
                and all(left[key] == right[key] for key in (
                    "extradata_hash", "sample_rate", "channels", "channel_layout", "time_base", "source_profile",
                ))
            ), selected[:1])
            data["volumes"] = _bundle(args, [group], _cover(args, rows), preview=True)
        else:
            data["dry_run"] = args.dry_run
            target = manifest_dir / ("detect-results.dry-run.json" if args.dry_run else "detect-results.json")

    elif args.stage == "trim":
        decisions = _existing_decisions(args)
        if args.dry_run:
            return {**inventory, "planned_cuts": sum(bool(row["head"] and row["tail"]) for row in decisions["episodes"])}
        rows = _parallel(lambda number: _scan_record(args, number, sources[number]), sources, args.jobs, "校验音源")
        data = {**decisions, "episodes": _trim(args, rows, decisions, preview=False)}
        target = manifest_dir / "trim-results.json"

    else:
        from audiobook_forge import volumes

        trimmed = _read(manifest_dir / "trim-results.json")
        decisions = _existing_decisions(args)
        planned = {row["number"]: (row["head"], row["tail"]) for row in decisions["episodes"]}
        applied = {row["number"]: (row["requested_head"], row["requested_tail"]) for row in trimmed["episodes"]}
        if trimmed["key"] != decisions["key"] or planned != applied:
            raise ValueError("检测参数、样本或切点改变后须重新裁切")
        _verified_trim(args, sources, trimmed)
        groups = volumes.split(trimmed["episodes"], min_count=args.min_count, max_count=args.max_count, hours=args.hours)
        if args.dry_run:
            return {**inventory, "volumes": [
                {"count": len(group), "numbers": [row["number"] for row in group],
                 "duration": sum(row["duration"] for row in group)} for group in groups
            ]}
        data = {**trimmed, "book": args.book, "author": args.author, "narrator": args.narrator,
                "volumes": _bundle(args, groups, _cover(args, _known(args, sources)), preview=False)}
        target = manifest_dir / "chapter-mapping.json"

    _save(target, data, args.output)
    from audiobook_forge import reports
    reports.write(args.output, args.stage, data)
    return data


def _samples(value: str) -> set[int]:
    try:
        return {int(part) for part in value.split(",")}
    except ValueError as error:
        raise argparse.ArgumentTypeError("样本用逗号分隔的集号指定") from error


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="只读扫描 AAC 音源、验证免转码裁切与分卷")
    parser.add_argument("stage", choices=("scan", "preview", "detect", "trim", "merge"),
                        help="扫描、试听、检测、裁切或分卷")
    parser.add_argument("-i", "--input", type=Path, required=True, help="从 1 开始连续编号的 M4A 音源目录")
    parser.add_argument("-o", "--output", type=Path, required=True, help="输出目录，须与音源目录相互独立")
    parser.add_argument("--book", help="书名（默认取输入目录名）")
    parser.add_argument("--author", default="", help="原著作者")
    parser.add_argument("--narrator", help="播讲者")
    parser.add_argument("--jobs", type=int, default=5,
                        help="并发任务上限（默认 %(default)s，试听封装最多 2，正式分卷最多 4）")
    parser.add_argument("--head", type=float, help="片头检测窗口（默认 45 秒）")
    parser.add_argument("--tail", type=float, help="片尾检测窗口（默认 25 秒）")
    parser.add_argument("--threshold", type=float, help="锚点 NCC 下限（大于 0 且不超过 1，默认从样本校准）")
    parser.add_argument("--min-count", type=int, default=50, help="每卷目标最少集数（默认 %(default)s）")
    parser.add_argument("--max-count", type=int, default=100, help="每卷最多集数（默认 %(default)s）")
    parser.add_argument("--hours", type=float, default=12.5, help="每卷目标时长（默认 %(default)s 小时）")
    parser.add_argument("--samples", type=_samples, default=set(),
                        help="逗号分隔的额外样本集号。自动抽样至少 10 集，含前两集。短书全选")
    parser.add_argument("--decisions", type=Path, help="裁切及分卷使用的检测清单（默认 manifests/detect-results.json）")
    parser.add_argument("--dry-run", action="store_true", help="查看阶段计划。detect 仍执行检测并写入独立清单和报告")
    parser.add_argument("--confirmed", action="store_true", help="在完成试听确认后启用正式分卷")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        args.input = args.input.expanduser().resolve(strict=True)
        args.output = args.output.expanduser().resolve()
        args.book = args.input.name if args.book is None else args.book
        if not args.input.is_dir():
            raise ValueError("输入必须是目录")
        if args.output.exists() and not args.output.is_dir():
            raise ValueError("输出必须是目录")
        if args.input.is_relative_to(args.output) or args.output.is_relative_to(args.input):
            raise ValueError("音源目录与输出目录必须相互独立")
        if (args.jobs < 1 or not 0 < args.min_count <= args.max_count
                or not math.isfinite(args.hours) or args.hours <= 0):
            raise ValueError("并发数、分卷集数和时长上限必须为正，最少集数不得超过最多集数")
        if not args.book.strip() or args.book in {".", ".."} or any(ch in args.book for ch in "/\\"):
            raise ValueError("书名不能为空或包含路径分隔符")
        if args.stage == "merge" and not (args.confirmed or args.dry_run):
            raise ValueError("正式分卷需要试听确认后指定 --confirmed")
        sources, inventory = _discover(args.input, args.output)
        if not sources or any(inventory[key] for key in ("missing_ranges", "duplicates", "invalid")):
            if args.stage == "scan" and not args.dry_run:
                _save(args.output / "manifests" / "manifest.json", {**inventory, "episodes": []}, args.output)
            raise ValueError(f"音源编号清单有误：{json.dumps(inventory, ensure_ascii=False)}")
        data = _run_stage(args, sources, inventory)
        if args.dry_run and args.stage != "detect":
            print(json.dumps(data, ensure_ascii=False, indent=2))
        else:
            print(f"{args.stage} 完成，共 {len(data['episodes'])} 集")
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"{args.stage} 失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

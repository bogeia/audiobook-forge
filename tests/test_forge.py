from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import forge
from audiobook_forge import reports


class ForgeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.source = self.root / "input"
        self.source.mkdir()
        self.output = self.root / "output"

    def test_discovers_numbered_titles_and_compacts_large_gaps(self):
        for name in ("0001 第一章.m4a", "第02集 第二章.M4A", "02 重复.m4a", "123456789.m4a"):
            (self.source / name).touch()
        rows, audit = forge._discover(self.source)
        self.assertEqual(list(rows), [1, 2, 123456789])
        self.assertEqual(audit["missing_ranges"], [[3, 123456788]])
        self.assertEqual(audit["duplicates"][0]["number"], 2)

    def test_preview_dry_run_samples_short_books_and_keeps_distributed_points(self):
        args = ["preview", "-i", str(self.source), "-o", str(self.output), "--dry-run"]
        for count in (1, 9, 10, 11, 71):
            for number in range(1, count + 1):
                (self.source / f"{number:04d}.m4a").touch()
            with self.subTest(count=count), redirect_stdout(StringIO()) as output:
                self.assertEqual(forge.main(args), 0)
                samples = json.loads(output.getvalue())["samples"]
                self.assertEqual(len(samples), min(10, count))
                self.assertEqual(samples[:2], [1, 2][:count])
                self.assertEqual(samples[-1], count)
                if count <= 10:
                    self.assertEqual(samples, list(range(1, count + 1)))
        self.assertTrue({1, 2, 11, 21, 31, 41, 51, 61, 71}.issubset(samples))
        self.assertFalse(self.output.exists())

    def test_extra_and_configuration_samples_keep_the_existing_training_set(self):
        sources = dict.fromkeys(range(1, 72))
        rows = [{"number": 35, "extradata_hash": "a"}, {"number": 36, "extradata_hash": "b"}]
        samples = forge._sample_numbers(sources, rows, forge._samples("3,3"))
        self.assertEqual(samples, [1, 2, 3, 11, 21, 31, 35, 36, 41, 51, 61, 71])
        with self.assertRaisesRegex(ValueError, "指定的样本集不存在"):
            forge._sample_numbers({1: self.source}, [], {2})

    def test_failed_single_episode_preview_preserves_previous_manifest(self):
        path = self.source / "0001.m4a"
        path.touch()
        manifest = self.output / "preview" / "preview-results.json"
        forge._save(manifest, {"key": "previous"}, self.output)
        row = {"number": 1, "path": str(path), "streams": []}
        with (patch.object(forge, "_scan_record", return_value=row),
              patch.object(forge, "_detect", return_value={"episodes": [row]}),
              patch.object(forge, "_trim", return_value=[row]),
              patch.object(forge, "_bundle", side_effect=ValueError("封装失败")) as bundle,
              redirect_stderr(StringIO())):
            self.assertEqual(forge.main(["preview", "-i", str(self.source), "-o", str(self.output)]), 1)
        self.assertEqual(bundle.call_args.args[1], [[row]])
        self.assertEqual(forge._read(manifest), {"key": "previous"})

    def test_only_formal_report_explains_volume_splitting(self):
        data = {"book": "示例", "episodes": [{"number": 1}], "volumes": [{"chapters": [{"number": 1}]}]}
        reports.write(self.output, "merge", data)
        report = (self.output / "reports" / "processing-report.md").read_text(encoding="utf-8")
        self.assertIn("每集对应一章", report)
        self.assertIn("AAC 配置兼容性、每卷集数和目标时长", report)
        reports.write(self.output, "preview", data)
        preview = (self.output / "preview" / "preview-report.md").read_text(encoding="utf-8")
        self.assertNotIn("分卷依据", preview)

    def test_merge_report_links_to_project_root(self):
        reports.write(self.output, "merge", {"episodes": [{"number": 1}]})
        report = (self.output / "reports" / "processing-report.md").read_text(encoding="utf-8")
        project = Path(forge.__file__).resolve().parent
        self.assertIn(f"项目目录 `{project}`", report)
        self.assertIn(f"[加工工具](<{project / 'forge.py'}>)", report)
        self.assertIn(f"[Apple 验收工具](<{project / 'verify_apple.swift'}>)", report)
        self.assertIn(f"[README](<{project / 'README.md'}>)", report)

    def test_merge_requires_confirmation_before_creating_outputs(self):
        with redirect_stderr(StringIO()) as errors:
            result = forge.main(["merge", "-i", str(self.source), "-o", str(self.output)])
        self.assertEqual(result, 1)
        self.assertIn("--confirmed", errors.getvalue())
        self.assertFalse(self.output.exists())

    def test_merge_finishes_other_volumes_and_reports_each_failed_volume(self):
        for number in range(1, 7):
            (self.source / f"{number:04d}.m4a").touch()
        rows = [{"number": number, "title": f"第 {number} 集", "output_sha256": "trimmed",
                 "head": 0, "tail": 0, "requested_head": 0, "requested_tail": 0}
                for number in range(1, 7)]
        manifests = self.output / "manifests"
        forge._save(manifests / "trim-results.json", {"key": "run", "episodes": rows}, self.output)

        def mux(group, pending, *, volume, **kwargs):
            if volume in {1, 3}:
                raise RuntimeError("验证失败的小样")
            pending.write_bytes(b"verified")
            return {"chapters": group, "duration": 2.0}

        with (patch.object(forge, "_existing_decisions", return_value={"key": "run", "episodes": rows}),
              patch.object(forge, "_verified_trim"),
              patch.object(forge, "ThreadPoolExecutor", wraps=forge.ThreadPoolExecutor) as executor,
              patch("audiobook_forge.volumes.split", return_value=[[row] for row in rows]),
              patch("audiobook_forge.volumes.merge", side_effect=mux) as merge,
              self.assertLogs(level="WARNING"), redirect_stderr(StringIO()) as errors):
            result = forge.main(["merge", "-i", str(self.source), "-o", str(self.output),
                                 "--confirmed", "--jobs", "9"])

        self.assertEqual(result, 1)
        executor.assert_called_once_with(max_workers=4)
        self.assertCountEqual([call.kwargs["volume"] for call in merge.call_args_list],
                              [1, 1, 1, 2, 3, 3, 3, 4, 5, 6])
        self.assertIn("4/6 卷通过", errors.getvalue())
        for failed in (1, 3):
            self.assertIn(f"第 {failed:02d} 卷", errors.getvalue())
        self.assertEqual(sorted(path.name for path in (self.output / "m4b").glob("*")),
                         [f"input-第{number:02d}卷.m4b" for number in (2, 4, 5, 6)])
        self.assertFalse((manifests / "chapter-mapping.json").exists())

    def test_merge_rejects_a_trim_receipt_for_different_cuts(self):
        (self.source / "0001.m4a").touch()
        manifests = self.output / "manifests"
        adjusted = manifests / "detect-results.seam-adjusted.json"
        forge._save(adjusted, {"key": "same-training", "input": str(self.source), "samples": [],
                              "episodes": [{"number": 1, "head": 2, "tail": 4}]}, self.output)
        forge._save(manifests / "trim-results.json", {"key": "same-training", "episodes": [
            {"number": 1, "requested_head": 3, "requested_tail": 4},
        ]}, self.output)

        with redirect_stderr(StringIO()) as errors:
            status = forge.main(["merge", "-i", str(self.source), "-o", str(self.output),
                                 "--confirmed", "--decisions", str(adjusted)])
        self.assertEqual(status, 1)
        self.assertIn("切点改变后须重新裁切", errors.getvalue())
        self.assertFalse((self.output / "m4b").exists())

    def test_output_within_input_is_rejected(self):
        with redirect_stderr(StringIO()) as errors:
            result = forge.main(["scan", "-i", str(self.source), "-o", str(self.source / "output")])
        self.assertEqual(result, 1)
        self.assertIn("相互独立", errors.getvalue())

    def test_rejects_audio_symlink_into_output_before_writing(self):
        target = self.output / "preview" / "0001.m4a"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"original")
        (self.source / "0001.m4a").symlink_to(target)
        with redirect_stderr(StringIO()) as errors:
            result = forge.main(["preview", "-i", str(self.source), "-o", str(self.output)])
        self.assertEqual(result, 1)
        self.assertIn("音源文件指向输出目录", errors.getvalue())
        self.assertEqual(target.read_bytes(), b"original")
        self.assertFalse((self.output / ".cache").exists())

    def test_scan_reuses_identical_content_and_invalidates_edited_file(self):
        path = self.source / "0001.m4a"
        path.write_bytes(b"old")
        args = SimpleNamespace(output=self.output)

        def probe(origin, number):
            return {"path": str(origin), "number": number}

        with patch.object(forge.media, "inspect_source", side_effect=probe) as inspect:
            first = forge._scan_record(args, 1, path)
            self.assertEqual(forge._scan_record(args, 1, path), first)
            path.write_bytes(b"new")
            changed = forge._scan_record(args, 1, path)
        self.assertEqual(inspect.call_count, 2)
        self.assertNotEqual(first["sha256"], changed["sha256"])

    def test_one_sided_detection_keeps_whole_episode_and_both_findings(self):
        source = {"number": 1, "title": "第一集", "path": "0001.m4a", "size": 123, "sha256": "abc",
                  "duration": 120.0, "codec": "aac", "profile": "HE-AAC", "bitrate": 64000,
                  "sample_rate": 44100, "channels": 2, "extradata_hash": "sha256"}
        decision = forge._decision(source, {"head": 25.0, "tail": 0.0})
        self.assertEqual((decision["head"], decision["tail"]), (0.0, 0.0))
        self.assertEqual((decision["detected_head"], decision["detected_tail"]), (25.0, 0.0))

    def test_formal_trim_reuses_verified_preview_and_detects_tampering(self):
        args = SimpleNamespace(output=self.output, jobs=1)
        source = {"number": 1, "path": str(self.source / "0001.m4a"), "sha256": "source-hash"}
        decisions = {"key": "run", "episodes": [{"number": 1, "source_path": source["path"],
                                                "source_sha256": source["sha256"], "head": 2, "tail": 3}]}

        def cut(row, target, head, tail):
            target.write_bytes(b"verified")
            return {"format": {"filename": str(target)}, "head": head, "tail": tail}

        with patch.object(forge.media, "trim", side_effect=cut) as trim:
            preview = forge._trim(args, [source], decisions, preview=True)[0]
            formal = forge._trim(args, [source], decisions, preview=False)[0]
            self.assertEqual(trim.call_count, 1)
            self.assertEqual(formal["output_sha256"], preview["output_sha256"])
            Path(formal["path"]).write_bytes(b"tampered")
            self.assertEqual(forge._trim(args, [source], decisions, preview=False)[0], formal)
            self.assertEqual(Path(formal["path"]).read_bytes(), b"verified")
            self.assertEqual(trim.call_count, 1)

    def test_trim_reprocesses_only_the_episode_with_an_adjusted_cut(self):
        args = SimpleNamespace(output=self.output, jobs=1)
        sources = [{"number": i, "path": str(self.source / f"{i:04d}.m4a"), "sha256": f"source-{i}"}
                   for i in (1, 2)]
        decisions = {"key": "same-training", "episodes": [
            {"number": row["number"], "source_path": row["path"], "source_sha256": row["sha256"],
             "head": 3.0, "tail": 4.0} for row in sources
        ]}

        def cut(row, target, head, tail):
            target.write_bytes(str(head).encode())
            return {"format": {}, "head": head, "tail": tail}

        with patch.object(forge.media, "trim", side_effect=cut) as trim:
            previous = forge._trim(args, sources, decisions, preview=False)
            decisions["episodes"][1]["head"] = 2.96
            adjusted = forge._trim(args, sources, decisions, preview=False)

        self.assertEqual([call.args[0]["number"] for call in trim.call_args_list], [1, 2, 2])
        self.assertEqual(previous[0]["output_sha256"], adjusted[0]["output_sha256"])
        self.assertNotEqual(previous[1]["output_sha256"], adjusted[1]["output_sha256"])


if __name__ == "__main__":
    unittest.main()

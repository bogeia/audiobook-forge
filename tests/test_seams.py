"""AAC packet-window tests. Set AUDIOBOOK_SEAM_MANIFEST for the original seam check."""

from dataclasses import replace
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import scan_seams
from audiobook_forge import media, volumes


class PacketWindowTests(unittest.TestCase):
    def setUp(self):
        headers = scan_seams._Headers(
            struct.pack(">5I", 0, 0, 0, 1000, 0), bytes(24),
            struct.pack(">5I", 0, 0, 0, 44100, 0), bytes(8) + b"soun",
            volumes._atom(b"smhd", bytes(8)) + volumes._atom(b"dinf", b""),
        )
        self.left = scan_seams.Window(headers, volumes._atom(b"mp4a", b"left"), "same-asc", (b"aa", b"bbb"),
                                      (2048, 2048))
        self.right = scan_seams.Window(headers, volumes._atom(b"mp4a", b"right"), "same-asc", (b"cccc", b"d"),
                                       (2048, 509))

    def test_same_asc_reuses_description_and_preserves_payloads(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "equal.m4a"
            scan_seams._write_pair(self.left, self.right, path)
            recovered = scan_seams.packet_window(path, -3, None)
            self.assertEqual(recovered.description, self.left.description)
            self.assertEqual(recovered.packets, (b"bbb", b"cccc", b"d"))
            self.assertEqual(recovered.lengths, (2048, 2048, 509))

    def test_distinct_asc_preserves_configuration_at_chunk_boundary(self):
        alternate = replace(self.right, asc="alternate-asc")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "distinct.m4a"
            scan_seams._write_pair(self.left, alternate, path)
            atoms = volumes._sample_table(path)
            self.assertEqual(atoms[b"stsd"], volumes._table(2) + self.left.description + alternate.description)
            self.assertEqual(scan_seams._entries(atoms[b"stsc"], 3), [[1, 2, 1], [2, 2, 2]])


@unittest.skipUnless(os.environ.get("AUDIOBOOK_SEAM_MANIFEST"), "需要真实裁切回执")
class RealSeamTest(unittest.TestCase):
    def test_reproduces_and_checks_the_earlier_first_packet(self):
        manifest = json.loads(Path(os.environ["AUDIOBOOK_SEAM_MANIFEST"]).read_bytes())
        rows = {row["number"]: row for row in manifest["episodes"]}
        left, right = rows[182], rows[183]
        previous = scan_seams.packet_window(left["path"], -65, None, asc=left["extradata_hash"])
        original = scan_seams.packet_window(right["source_path"], 474, 539, asc=right["extradata_hash"])
        error = scan_seams.test_pair(previous, original)
        self.assertIn("illegal icc", error)
        packet = media.packets(Path(right["source_path"]))[474]
        active = {**right, "head": packet.pts / right["sample_rate"], "packet_start": 474}
        candidates = scan_seams._candidates(left, active, previous, original, error)
        self.assertEqual(candidates[0]["adjusted_packet_start"], 473)
        self.assertEqual(candidates[0]["retest_stderr"], "")
        self.assertLessEqual(candidates[0]["head_matched_end"], candidates[0]["removed_head_seconds"])


if __name__ == "__main__":
    unittest.main()

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audiobook_forge.media import Packet, _choose_packets, _verify_payload


class PacketTests(unittest.TestCase):
    def test_rounds_toward_retained_audio_and_excludes_partial_packets(self):
        packets = [
            Packet(-3, 4, 1, 0, skip_samples=3),
            Packet(1, 4, 1, 1), Packet(5, 4, 1, 2), Packet(9, 4, 1, 3),
            Packet(13, 4, 1, 4), Packet(17, 2, 1, 5, discard_padding=2),
        ]
        self.assertEqual(_choose_packets(packets, 0, 19, 6, 4), (2, 5))
        self.assertEqual(_choose_packets(packets, 0, 19, 0, 0), (1, 5))

    def test_rejects_gap_inside_the_retained_packets(self):
        packets = [Packet(0, 4, 1, 0), Packet(8, 4, 1, 1)]
        with self.assertRaisesRegex(ValueError, "连续"):
            _choose_packets(packets, 0, 12, 0, 0)

    def test_rejects_changed_bytes_even_when_packet_sizes_match(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            output = Path(directory) / "output"
            source.write_bytes(b".abcd")
            output.write_bytes(b"abXd")
            original = [Packet(5, 4, 2, 1), Packet(9, 4, 2, 3)]
            result = [Packet(0, 4, 2, 0), Packet(4, 4, 2, 2)]
            with self.assertRaisesRegex(ValueError, "第 2 个"):
                _verify_payload(source, output, original, result)


if __name__ == "__main__":
    unittest.main()

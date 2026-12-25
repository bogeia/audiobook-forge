from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from audiobook_forge.media import Packet
from audiobook_forge.volumes import _Episode, _SWITCHABLE_AAC, _atom, _episode, _ffmetadata, _prepare_episodes, split


def episodes(count, *, start=1, duration=660, config="a"):
    return [{"number": number, "duration": duration, "codec": "aac", "extradata_hash": config}
            for number in range(start, start + count)]


class VolumeSplitTests(unittest.TestCase):
    def test_balances_tail_without_dropping_or_reordering_episodes(self):
        rows = episodes(131)
        volumes = split(list(reversed(rows)))
        self.assertEqual(sorted(map(len, volumes)), [65, 66])
        self.assertEqual([row for volume in volumes for row in volume], rows)

    def test_prefers_hours_within_the_target_range(self):
        self.assertEqual(list(map(len, split(episodes(180, duration=810)))), [60, 60, 60])

    def test_preserves_order_around_an_incompatible_configuration(self):
        first = episodes(60)
        different = episodes(1, start=61, config="b")
        last = episodes(60, start=62)
        self.assertEqual(split(first + different + last), [first, different, last])

    def test_joins_both_verified_aac_configurations(self):
        rows = episodes(72)
        first, second = sorted(_SWITCHABLE_AAC)
        for row in rows:
            row.update(sample_rate=44100, channels=2, channel_layout="stereo", codec_tag="mp4a", time_base="1/44100",
                       extradata_hash=first if row["number"] % 2 else second)
        self.assertEqual(split(rows), [rows])

    def test_profile_detection_may_differ_after_a_trim(self):
        rows = episodes(2)
        rows[0].update(profile="HE-AACv2", source_profile="HE-AACv2")
        rows[1].update(profile="HE-AAC", source_profile="HE-AACv2")
        self.assertEqual(split(rows), [rows])


class UntrimmedTimelineTests(unittest.TestCase):
    def check_episode(self, movie_duration, nominal):
        rate, skip = 44100, 7106
        raw_start = Packet(0, 2048, 278, 110)
        raw_end = Packet(28127232, 194, 278, 2048, discard_padding=1854)
        physical_end = raw_end.pts + raw_end.duration
        timed = [raw_start._replace(pts=-skip, skip_samples=skip, discard=True),
                 raw_end._replace(pts=raw_end.pts - skip)]
        handler = _atom(b"hdlr", b"\0" * 8 + b"soun")
        mdhd = _atom(b"mdhd", b"\0" * 12 + struct.pack(">II", rate, physical_end))
        mdia = _atom(b"mdia", mdhd + handler + _atom(b"minf", _atom(b"stbl", b"")))
        edts = _atom(b"edts", _atom(b"elst", struct.pack(">IIIiI", 0, 1, movie_duration, skip, 1 << 16)))
        mvhd = _atom(b"mvhd", b"\0" * 12 + struct.pack(">II", 1000, movie_duration))
        movie = _atom(b"moov", mvhd + _atom(b"trak", edts + mdia))
        with TemporaryDirectory() as work:
            path = Path(work) / "0051.m4a"
            path.write_bytes(movie)
            row = {"number": 51, "path": str(path), "size": len(movie), "start_pts": 0,
                   "duration": nominal / rate, "initial_padding": skip, "duration_ts": nominal}
            with patch("audiobook_forge.volumes.media.packets", side_effect=([raw_start, raw_end], timed)):
                return _episode(row, rate)

    def test_subject_to_movie_clock_rounding_the_physical_audio_end_is_authoritative(self):
        result = self.check_episode(637649, 28120321)
        self.assertEqual((result.media_length, result.skip, result.duration), (28127426, 7106, 28120320))

    def test_rejects_an_overrun_larger_than_a_movie_clock_tick(self):
        with self.assertRaisesRegex(ValueError, "MP4 时间粒度"):
            self.check_episode(637651, 28120409)


class ApplePrerollTests(unittest.TestCase):
    def test_only_a_config_switch_into_untrimmed_audio_adds_silence(self):
        rows = episodes(4)
        for row, asc in zip(rows, ("a", "a", "b", "a"), strict=True):
            row.update(extradata_hash=asc, title=str(row["number"]))
        audio = [_Episode(row, Path(f"{row['number']}.m4a"), 4096, skip, 4096 - skip)
                 for row, skip in zip(rows, (962, 962, 0, 962), strict=True)]
        with (patch("audiobook_forge.volumes._episode", side_effect=audio),
              patch("audiobook_forge.volumes.media._run", return_value=b"\0" * 8) as decode):
            result = _prepare_episodes(rows, 44100)
        decode.assert_called_once()
        self.assertEqual([episode.preroll for episode in result], [0, 0, 0, 1])
        self.assertEqual(result[-1].duration, audio[-1].duration)
        self.assertEqual(result[-1].presented_duration, audio[-1].duration + 1)
        self.assertIn(f"END={sum(episode.duration for episode in audio) + 1}\n", _ffmetadata(result, 44100))

    def test_nonzero_priming_sample_is_rejected(self):
        rows = episodes(1) + episodes(1, start=2, config="b")
        audio = [_Episode(row, Path(f"{row['number']}.m4a"), 4096, 962, 3134) for row in rows]
        with (patch("audiobook_forge.volumes._episode", side_effect=audio),
              patch("audiobook_forge.volumes.media._run", return_value=b"\0" * 7 + b"\1"),
              self.assertRaisesRegex(ValueError, "首采样未验证为双声道静音")):
            _prepare_episodes(rows, 44100)


if __name__ == "__main__":
    unittest.main()

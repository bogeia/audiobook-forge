"""Focused detector checks. AUDIOBOOK_TEST_INPUT enables the real-audio checks."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

import forge
from audiobook_forge import detect, media


TRAIN = (
    1, 2, 4, 12, 30, 60, 110, 150, 200, 250, 299, 300, 350, 400, 450, 499, 500,
    501, 502, 550, 600, 650, 700, 750, 762, 800, 850, 900, 950, 999, 1000, 1001,
    1002, 1050, 1080, 1082,
)
HOLDOUT = (
    (6, 36, 76, 116, 156, 196, 236, 276, 316, 356, 396, 436, 476),
    (513, 533, 573, 613, 653, 693, 733, 773, 813, 853, 893, 933, 973),
    (1003, 1008, 1015, 1021, 1027, 1033, 1039, 1045, 1051, 1057, 1063, 1069, 1075, 1081),
)


class WaveformTest(unittest.TestCase):
    def test_ncc_finds_time_shift_and_gain(self):
        wave = np.random.default_rng(906).normal(0, 0.1, 1000).astype(np.float32)
        observed = np.pad(wave * 0.43 + 0.03, (127, 59))
        scores = detect._ncc(observed, wave)
        self.assertEqual(int(np.argmax(scores)), 127)
        self.assertGreater(float(scores[127]), 0.9999)

    def test_pause_keeps_a_quiet_margin_next_to_speech(self):
        rms = np.full((100, 2), 0.05, np.float32)
        rms[30:70] = 0
        edge = detect._Edge(np.zeros(100 * detect._HOP), rms, rms, 0)
        self.assertEqual(detect._find_pause(edge, 30 * detect._HOP), (50, 30, 70))
        self.assertIsNone(detect._find_pause(edge, 20 * detect._HOP))

    def test_train_and_analyze_reject_unmatched_audio_before_repeated_intro(self):
        rng = np.random.default_rng(42)
        rate = detect._PCM_RATE

        def noise(frames):
            return rng.normal(0, 0.1, (frames, 2)).astype("<f4")

        pause = np.zeros((rate // 2, 2), dtype="<f4")
        intro = np.concatenate((pause, noise(4 * rate), pause))
        clips = {str(n): np.concatenate((intro, noise(rate))) for n in (1, 2, 3)}
        clips["3"][:len(pause)] = noise(len(pause))
        rows = [{"number": n, "path": str(n), "duration": 6} for n in (1, 2, 3)]

        def decode(args, **_):
            clip = clips[args[args.index("-i") + 1]]
            return subprocess.CompletedProcess(args, 0, stdout=clip.tobytes())

        with patch("audiobook_forge.detect.subprocess.run", side_effect=decode):
            model, _ = detect.train(rows[:2])
            matched = detect.analyze(rows[0], model)
            unmatched = detect.analyze(rows[2], model)

        self.assertEqual(matched["head_template"], 2)
        self.assertEqual(matched["head"], 4.7)
        self.assertEqual(matched["tail"], 0)
        self.assertEqual(unmatched["head"], 0)
        self.assertIn("未匹配", unmatched["head_reason"])


@unittest.skipUnless(os.environ.get("AUDIOBOOK_TEST_INPUT"), "需要真实音频目录")
class RealAudioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        selected = (1, 2, 150, 250, 400, 502, 650, 1002, *(n for group in HOLDOUT for n in group))
        root = Path(os.environ["AUDIOBOOK_TEST_INPUT"]).resolve(strict=True)
        sources, inventory = forge._discover(root)
        required = set(TRAIN) | set(selected)
        missing = sorted(required.difference(sources))
        duplicates = [item["number"] for item in inventory["duplicates"] if item["number"] in required]
        if missing or duplicates:
            raise ValueError(f"回归样本缺号 {missing}，重号 {duplicates}")
        numbers = sorted(required)
        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = pool.map(media.probe, (sources[n] for n in numbers))
            cls.rows = {n: {"number": n, **row} for n, row in zip(numbers, rows)}
        cls.model, cls.summary = detect.train([cls.rows[n] for n in TRAIN])
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = pool.map(lambda n: detect.analyze(cls.rows[n], cls.model), selected)
            cls.results = dict(zip(selected, results))

    def test_first_two_episodes_use_cross_episode_evidence(self):
        for number in (1, 2):
            result = self.results[number]
            with self.subTest(number=number):
                self.assertLess(abs(result["head"] - 22), 0.35)
                self.assertLess(abs(result["tail"] - 9.5), 0.35)
                self.assertNotEqual(result["head_template"], number)
                self.assertNotEqual(result["tail_template"], number)

    def test_alternate_repeats_and_unknown_audio(self):
        for number, template in ((250, 650), (650, 250)):
            with self.subTest(alt_head=number):
                self.assertEqual(self.results[number]["head_template"], template)
                self.assertGreater(self.results[number]["head"], 21)
        for number, template in ((150, 502), (502, 150)):
            with self.subTest(alt_tail=number):
                self.assertEqual(self.results[number]["tail_template"], template)
                self.assertGreater(self.results[number]["tail"], 14)
        self.assertEqual(self.results[400]["tail"], 0)
        self.assertEqual(self.results[1002]["head"], 0)
        self.assertIn("未匹配", self.results[1002]["head_reason"])

    def test_dispersed_holdout(self):
        self.assertFalse(set(TRAIN).intersection(n for group in HOLDOUT for n in group))
        for group in HOLDOUT:
            accepted = 0
            for number in group:
                result = self.results[number]
                with self.subTest(number=number):
                    json.dumps(result, allow_nan=False)
                    for side in ("head", "tail"):
                        self.assertEqual(bool(result[side]), not result[f"{side}_reason"])
                        if result[side]:
                            self.assertNotEqual(result[f"{side}_template"], number)
                            self.assertLess(result[side], self.rows[number]["duration"])
                    accepted += bool(result["head"] and result["tail"])
            self.assertGreaterEqual(accepted, 10, (group, accepted))


if __name__ == "__main__":
    unittest.main()

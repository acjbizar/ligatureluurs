#!/usr/bin/env python3
"""Regression checks for the actual ink geometry at all default weights.

Run from the repository root: python tools/test-metrics.py
"""
import importlib.util
import sys
import unittest
from pathlib import Path

from ligatureluurs_metrics import INK_BASELINE, CAP_HEIGHT, X_HEIGHT

spec = importlib.util.spec_from_file_location(
    "ligatureluurs_svgs", Path(__file__).with_name("generate-svgs.py")
)
generator = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = generator
spec.loader.exec_module(generator)


class InkMetricsTest(unittest.TestCase):
    def test_reference_letters(self):
        for stroke in (70.0, 90.0, 120.0):
            with self.subTest(stroke=stroke):
                m = generator.Metrics(stroke=stroke)
                pen = generator.Mono(stroke=stroke)
                upper = generator.build_uppercase(m, pen)
                lower = generator.build_lowercase(m, pen)
                for char, glyphs, height in (
                    ("H", upper, CAP_HEIGHT),
                    ("O", upper, CAP_HEIGHT),
                    ("x", lower, X_HEIGHT),
                    ("n", lower, X_HEIGHT),
                    ("a", lower, X_HEIGHT),
                ):
                    with self.subTest(char=char):
                        g, _ = glyphs[char]
                        self.assertTrue(g.is_valid)
                        _, top, _, bottom = g.bounds
                        self.assertAlmostEqual(INK_BASELINE - top, height, delta=1)
                        self.assertAlmostEqual(bottom, INK_BASELINE, delta=1)
                # Round o retains its small optical overshoot.
                _, top, _, bottom = lower["o"][0].bounds
                self.assertAlmostEqual(INK_BASELINE - top, X_HEIGHT, delta=4)
                self.assertAlmostEqual(bottom, INK_BASELINE, delta=4)

    def test_regular_lowercase_system(self):
        m = generator.Metrics(stroke=90.0)
        pen = generator.Mono(stroke=90.0)
        lower = generator.build_lowercase(m, pen)
        for ch in "ceghimnorstuvwxyz":
            g, _ = lower[ch]
            self.assertTrue(g.is_valid, ch)
            self.assertFalse(g.is_empty, ch)
        # Shared stem/shoulder geometry retains the reference body.
        for ch in "mnuvwxz":
            _, top, _, bottom = lower[ch][0].bounds
            self.assertAlmostEqual(INK_BASELINE - top, X_HEIGHT, delta=1, msg=ch)
            self.assertAlmostEqual(bottom, INK_BASELINE, delta=1, msg=ch)
        # Descenders now share the same nominal bottom.
        for ch in "gpqyj":
            self.assertAlmostEqual(lower[ch][0].bounds[3], 970, delta=1, msg=ch)
        # Dotted i has exactly two separate components.
        self.assertEqual(len(lower["i"][0].geoms), 2)
        # The g bowl remains open internally (one counter).
        self.assertEqual(len(lower["g"][0].interiors), 1)

    def test_period_baseline(self):
        for stroke in (70.0, 90.0, 120.0):
            m = generator.Metrics(stroke=stroke)
            g, _ = generator.build_punctuation(m, generator.Mono(stroke))["."]
            self.assertAlmostEqual(g.bounds[3], INK_BASELINE, delta=1)


if __name__ == "__main__":
    unittest.main()

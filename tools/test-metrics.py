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
        # Closed bowls must retain a counter; the g hook and the
        # upper a hook must remain open (no accidental extra counters).
        for ch in "abdegopq":
            self.assertEqual(lower[ch][0].geom_type, "Polygon", ch)
            self.assertEqual(len(lower[ch][0].interiors), 1, ch)

        # Prove the intended exact construction relationships, allowing
        # only floating-point roundoff from the geometry library.
        from shapely import affinity
        top = m.X_TOP + generator.X_TOP_INSET
        mid = (top + m.BASE) / 2.0
        for first, second in (("n", "u"), ("m", "w")):
            g, width = lower[first]
            rotated = affinity.rotate(g, 180.0, origin=(width / 2.0, mid))
            self.assertLess(rotated.symmetric_difference(lower[second][0]).area, 0.001)
        for first, second in (("b", "d"), ("p", "q")):
            g, width = lower[first]
            reflected = affinity.scale(g, xfact=-1, yfact=1, origin=(width / 2.0, mid))
            self.assertLess(reflected.symmetric_difference(lower[second][0]).area, 0.001)

        # A full straight horizontal beam survives in the square bay.
        # Probe halfway between the first and second stems at its centerline.
        from shapely.geometry import Point
        left = m.LC_W / 2.0 - generator.T.BAY / 2.0
        beam_mid = left + generator.T.BAY / 2.0
        self.assertTrue(lower["m"][0].covers(Point(beam_mid, top)))
        self.assertTrue(lower["w"][0].covers(Point(lower["w"][1] - beam_mid, m.BASE)))

    def test_beam_and_tangent_refinements(self):
        for stroke in (70.0, 90.0, 120.0):
            with self.subTest(stroke=stroke):
                m = generator.Metrics(stroke=stroke)
                pen = generator.Mono(stroke=stroke)
                lower = generator.build_lowercase(m, pen)
                digits = generator.build_digits(m, pen)
                upper = generator.build_uppercase(m, pen)
                for ch, shapes, counters in (
                    ("e", lower, 1), ("g", lower, 1), ("s", lower, 0),
                    ("S", upper, 0), ("2", digits, 0), ("3", digits, 0),
                    ("4", digits, 1),
                ):
                    g, _ = shapes[ch]
                    self.assertTrue(g.is_valid, ch)
                    self.assertEqual(g.geom_type, "Polygon", ch)
                    self.assertEqual(len(g.interiors), counters, ch)
                self.assertAlmostEqual(lower["g"][0].bounds[3], 970, delta=1)
                _, top, _, bottom = upper["S"][0].bounds
                self.assertAlmostEqual(INK_BASELINE - top, CAP_HEIGHT + 2, delta=1)
                self.assertAlmostEqual(bottom, INK_BASELINE + 2, delta=1)
                for ch in "es":
                    _, top, _, bottom = lower[ch][0].bounds
                    self.assertAlmostEqual(INK_BASELINE - top, X_HEIGHT + 2, delta=1)
                    self.assertAlmostEqual(bottom, INK_BASELINE + 2, delta=1)

    def test_regular_refinement(self):
        m = generator.Metrics(stroke=90.0)
        pen = generator.Mono(stroke=90.0)
        upper = generator.build_uppercase(m, pen)
        lower = generator.build_lowercase(m, pen)
        digits = generator.build_digits(m, pen)
        self.assertGreater(upper["I"][0].bounds[2] - upper["I"][0].bounds[0], 300)
        self.assertEqual(len(lower["j"][0].geoms), 2)
        for ch in "0123456789":
            g = digits[ch][0]
            self.assertTrue(g.is_valid, ch)
            self.assertAlmostEqual(INK_BASELINE - g.bounds[1], CAP_HEIGHT, delta=3, msg=ch)
            self.assertAlmostEqual(g.bounds[3], INK_BASELINE, delta=3, msg=ch)
        for ch in "ae g".replace(" ", ""):
            self.assertEqual(len(lower[ch][0].interiors), 1, ch)

    def test_optical_spacing(self):
        from optical_kerning import optical_pairs
        a = [(0, 0), (100, 0), (100, 500), (0, 500)]
        b = [(0, 0), (100, 0), (100, 500), (0, 500)]
        pairs, report = optical_pairs({65: "A", 66: "B"},
                                     {"A": [a], "B": [b]},
                                     {"A": (300, 0), "B": (300, 0)}, [])
        self.assertIn(("A", "B", -25), pairs)
        self.assertEqual(len(report), 4)
        self.assertTrue(all(pair["clearance_after"] >= 50 for pair in report))
        self.assertTrue(all(pair["box_gap_after"] >= 35 for pair in report))

    def test_stroke_grammar(self):
        from stroke_grammar import stem_bays
        m = generator.Metrics(stroke=90.0)
        shapes = generator.build_stem_grammar(m)
        for ch, (skeleton, width) in shapes.items():
            self.assertTrue(all(len(p) >= 2 for p in skeleton.paths()), ch)
            self.assertTrue(skeleton.record(), ch)
        for count in (1, 2, 3, 4):
            skeleton = stem_bays(150, 325, 735, count=count)
            self.assertEqual(len(skeleton.chains), count)
            self.assertEqual(skeleton.chains[0][2].role, "beam")
            beam = skeleton.chains[0][2].points
            self.assertAlmostEqual(beam[-1][0] - beam[0][0], count*300 - 225)
        n = shapes["n"][0]
        u = shapes["u"][0]
        for nc, uc in zip(n.chains, u.chains):
            for ns, us in zip(nc, uc):
                for a, b in zip(ns.points, us.points):
                    self.assertAlmostEqual(a[0] + b[0], m.LC_W)

    def test_first_ligature_repertoire(self):
        from stroke_grammar import UPPER_BEAM, LOWER_BEAM
        m = generator.Metrics(stroke=90.0)
        pen = generator.Mono(stroke=90.0)
        lower = generator.build_lowercase(m, pen)
        ligatures = {seq: value for seq, value in generator.build_ligature_grammar(m).items()
                     if set(seq) <= set(UPPER_BEAM) | set(LOWER_BEAM)}
        self.assertEqual(len(ligatures), 90)
        counts = {**UPPER_BEAM, **LOWER_BEAM}
        for seq, (skeleton, width) in ligatures.items():
            with self.subTest(sequence=seq):
                shape = pen.union(*(pen.line(path) for path in skeleton.paths()))
                self.assertTrue(shape.is_valid)
                self.assertFalse(shape.is_empty)
                self.assertEqual(shape.geom_type, "Polygon")
                self.assertAlmostEqual(width, m.LC_W + (sum(counts[ch] for ch in seq) - 1) * generator.T.BAY)
                self.assertAlmostEqual(shape.bounds[1],
                    INK_BASELINE - (CAP_HEIGHT if "h" in seq else X_HEIGHT), delta=1)
                self.assertAlmostEqual(shape.bounds[3], 970 if "y" in seq else INK_BASELINE, delta=1)
        # Intentional equivalence: nn and uu may look identical to m and w.
        for seq, single in (("nn", "m"), ("uu", "w")):
            skeleton, width = ligatures[seq]
            shape = pen.union(*(pen.line(path) for path in skeleton.paths()))
            self.assertEqual(width, lower[single][1])
            self.assertLess(shape.symmetric_difference(lower[single][0]).area, .001)

    def test_crossbar_ligatures(self):
        for stroke in (70.0, 90.0, 120.0):
            m = generator.Metrics(stroke=stroke)
            pen = generator.Mono(stroke=stroke)
            ligatures = generator.build_crossbar_ligatures(m)
            self.assertEqual(len(ligatures), 30)
            self.assertEqual(len(generator.build_ligature_grammar(m)), 120)
            for seq, (skeleton, width) in ligatures.items():
                with self.subTest(sequence=seq, stroke=stroke):
                    bars = [s for c in skeleton.chains for s in c
                            if s.role == "shared-crossbar"]
                    self.assertEqual(len(bars), 1)
                    self.assertEqual(bars[0].points[0][1], bars[0].points[-1][1])
                    self.assertEqual(len(skeleton.dots), int(seq.endswith("i")))
                    shape = generator.render_skeleton(pen, skeleton)
                    self.assertTrue(shape.is_valid)
                    self.assertFalse(shape.is_empty)
                    self.assertEqual(shape.geom_type, "MultiPolygon" if seq.endswith("i") else "Polygon")
                    if seq.endswith("i"):
                        self.assertEqual(len(shape.geoms), 2)
                    self.assertAlmostEqual(shape.bounds[3], INK_BASELINE, delta=1)
                    self.assertGreaterEqual(shape.bounds[0], 0)
                    self.assertLessEqual(shape.bounds[2], width)

    def test_period_baseline(self):
        for stroke in (70.0, 90.0, 120.0):
            m = generator.Metrics(stroke=stroke)
            g, _ = generator.build_punctuation(m, generator.Mono(stroke))["."]
            self.assertAlmostEqual(g.bounds[3], INK_BASELINE, delta=1)


if __name__ == "__main__":
    unittest.main()

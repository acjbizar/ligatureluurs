# Lowercase construction

Regular (400) is the design reference. Variable-font interpolation is
retained but is not the current release target.

## Dimensions

1,000 UPM, 750 cap height, 500 x-height, 90-unit Regular pen. The
nominal descender remains 190 units. The principal horizontal grid is
25 units, the stem-to-stem bay is 300, and the rounded shoulder runs
175 units horizontally and 150 vertically. Optical overshoot is 2 units.

## Construction families

- **Horizontal beams:** a square bay is a deliberate design feature.
  The m uses a square bay followed by a rounded bay. The w is the
  exact half-turn of m, so it has the corresponding horizontal beam.
  Do not replace these with conventional repeated arches.
- **Stems:** n is one rounded bay; h extends its left stem; u is the
  exact half-turn of n; y extends the right stem of u.
- **Bowls:** b/d/p/q share a D-like body and a short horizontal beam,
  with the mirrored body and appropriate ascender/descender extension.
  c/e/g/o use a separate elliptical primitive, with an optically wider
  e and a raised crossbar. The g tail turns into a horizontal beam at
  the same descender limit as p/q/y.
- **a:** a full-width open top hook and closed lower bowl meet the
  right stem; a short straight beam remains at the top.
- **Crossbars:** f and t have the same right-facing crossbar height
  and length, with the f hook using the shared Bezier corner helper.
- **r:** open shoulder constructed with those same corner primitives.
- **s:** two opposing elliptical turns connected by horizontal beams,
  with tangent joins and the common optical overshoot.
- **Numerals:** 2 uses an analytic tangent from its upper ellipse to
  its diagonal and horizontal foot. 3 uses two right-facing elliptical
  bowls and tangent corner terminals.
- **Diagonals:** v/x/k/z use grid-based endpoints.
- **Spacing:** classify the actual edge geometry; w and y are stems,
  not diagonals. Right-facing f/t terminals kern before round-entry
  letters by 40 units (45 before s); implemented in GPOS and legacy
  SVG hkern. Pair values remain a starting point for Regular; large-scale
  ligature generation is deferred.

The shared bay, beam and attachment coordinates are intended to make
future ligatures composable at the centerline level, rather than by
blindly overlapping completed glyph outlines.

## Proof

    python tools/generate-svgs.py
    python tools/generate-fonts.py --static
    python tools/test-metrics.py

Compare hamburgefontsiv, minimum, minimums, avenue, wavy, geography,
debpq, office, strong and type. Review the Regular outlines before
making changes to the uppercase or numerals.

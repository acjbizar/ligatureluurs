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
- **S/s:** the same beam-serpent primitive: two opposing elliptical
  turns, three horizontal beams and tangent joins, with 2 units of
  optical overshoot. Capital S uses wider turns and a slightly raised
  middle beam; lowercase s keeps its established dimensions.
- **Numerals:** 2 uses an analytic tangent from its upper ellipse to
  its diagonal and horizontal foot. 3 uses two right-facing elliptical
  bowls and 45-degree arc terminals, not upright hooks. 4 uses a wider
  triangular counter without changing stroke weight.
- **Diagonals:** v/x/k/z use grid-based endpoints.
- **Spacing:** classify the actual edge geometry; w and y are stems,
  not diagonals. Right-facing f/t terminals kern before round-entry
  letters by 40 units (45 before s, 55 for f before c/e/o/g/q).
  Projecting capitals T/F/L/V also receive modest corrections before
  appropriate letters. These are implemented in GPOS and legacy SVG
  hkern. Pair values are starting points for Regular; large-scale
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

## Regular refinement and experimental spacing

- Raise the a's middle beam 25 units and open the upper hook. The e's bar
  moves down 12.5 units from the previous revision; shorten its lower terminal.
- Shorter f hook and shared 150-unit crossbars on f/t.
- G's horizontal terminal is slightly longer; g, j and J share the
  beam-tail primitive. Capital I has symmetric beams; l and 1 retain their shapes.
- Lining numerals share the cap-height and baseline; round overshoot is 2 units.
- Experimental optical kerning measures median opposing contour gaps at 10-unit
  scanlines, targets 135 units and checks filled-outline distance (25 units).
  The initial range is -150 to +40 units; the report records manual and optical
  values. This is not a replacement for visual review. It applies only to
  static builds, across Latin letters and numerals. Default manual GPOS remains.

Compare two separately named font files:

    python tools/generate-fonts.py --static
    python tools/generate-fonts.py --static --optical-kerning --filename ligatureluurs-optical --family "Ligatureluurs Optical"

Load both in tools/letter-sample.html with Compare Optical (400).
See data/optical-kerning.json.

## Soft geometry and stroke grammar

The Regular reference remains a 90-unit circular pen at 750/500 ink
heights. The goal is controlled, smooth curvature rather than rigid
construction or handwritten modulation. The shared quarter-turn uses
the standard cubic ellipse approximation (kappa = 0.55228475).

The lowercase stem family now uses tools/stroke_grammar.py. Its continuous
chains contain named stem, beam, entry-turn and shoulder segments, with
endpoints and tangent directions. The 50-unit entry turn softens the
outer corner; the 175 x 150 shoulder and 300-unit bay remain. m retains
a long horizontal beam and its internal stem, and w remains its exact
half-turn. h/y extend n/u. r uses an open shoulder with the same entry.

To inspect the construction data:

    python tools/generate-svgs.py --grammar-out data/stroke-grammar.json

This covers h/m/n/r/u/w/y; it is not yet a full-alphabet grammar or a
ligature generator. A multi-bay chain can be extended parametrically,
but repeated letters must remain distinguishable from m/w. Future
ligature rules must validate legibility, counters, spacing and shaping.

Experimental optical kerning v2 uses a 165-unit median target, 65%
strength relative to the manual pair, 50-unit true outline clearance,
35-unit horizontal bounding-box clearance, -95/+55 normal correction
limits (safety may require more loosening). The report records both
clearances. Ordinary spacing should not look like accidental ligatures.


## First compositional ligatures

The full SVG build now includes 90 sequences in addition to the 85
single-character sketches. The repertoire is deliberately experimental:

- 36 upper-beam pairs/triples from h/m/n and 36 lower-beam pairs/triples
  from u/w/y (9 pairs + 27 triples per family).
- 18 mixed-orientation pairs, joining upper and lower beams on a shared
  post. A run uses one beam and its internal posts, with the original
  shoulder and entry curves at its outer ends.
- h retains an ascender at the start of its bay; y retains a descender
  at the end of its bay.
- nn may look identical to m, and uu to w. This is intentional; the
  source text stays intact. No substitutions involving existing
  ligature glyph IDs are added, so longer strings are chunked into
  supported sequences rather than recursively fused.

The existing multi-codepoint SVG convention supplies the OpenType liga
feature; longer input sequences are listed first. Toggle Ligatures
(liga) in tools/letter-sample.html and use its Ligatures preset to
compare. The default Regular and optional Optical build both include
the same outlines and substitutions. Optical kerning still covers
single-character pairs, not ligature-to-letter edges.

    python tools/generate-svgs.py --grammar-out data/stroke-grammar.json
    python tools/generate-fonts.py --static
    python tools/test-metrics.py

A partial --chars run does not regenerate ligatures; --no-ligatures
skips writing new ligature sketches but does not delete existing ones.
Use a fresh output directory for a build without those sketches.
Variable-font compatibility is not a goal of this iteration.


## Shared crossbar ligatures

The full repertoire now contains 120 sequences: 90 stem/bay ligatures
and 30 crossbar ligatures. The latter use the same unbarred f/t
skeletons as the standalone letters, a 350-unit stem pitch, and a
single continuous beam at the existing crossbar height.

- Every two- and three-letter sequence of f/t (12).
- One or two f/t followed by i/l/h (18).
- Preserve the i dot and h shoulder; stop the bar at their main stem
  (also for l). A final f/t keeps its 150-unit terminal projection.

Both the Ligatures and Crossbars presets in tools/letter-sample.html
show the new repertoire and sample words. Toggle liga to compare.
No font binaries are published by this change; build locally.

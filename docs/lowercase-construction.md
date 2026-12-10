# Lowercase construction

The Regular (400) master is the current design reference. The other
weights and interpolation are retained but are not the current release
target.

- Body ink height: 500 units; cap ink height: 750 units; Regular
  monoline pen: 90 units.
- `c e g o` use a shared ellipse, with 2 units of round overshoot.
  The `g` attaches its descending stem tangentially to the right of that
  ellipse; `g j p q y` share a nominal descender line.
- `h n m` share the final shoulder geometry; `u y` use the corresponding
  rounded bottom, and `w` uses the same corner proportions.
- `f t` keep the right-facing crossbar at a shared height.
- `i j` share dot diameter and clear-space ratios relative to the pen.
- `s` retains its existing Bezier skeleton, fitted to the common body.
- Spacing is a first optical pass by edge class, not pair kerning.
  Stroke endpoints and attachment positions should be reusable for future
  ligatures. Do not generate thousands of substitutions until the
  individual glyphs and their shared construction are visually approved.

Regenerate the source glyphs and static Regular font:

    python tools/generate-svgs.py
    python tools/generate-fonts.py --static
    python tools/test-metrics.py

Compare `hamburgefontsiv`, `minimum`, `geography`, `office`,
`strong`, and `type` in the letter proof.

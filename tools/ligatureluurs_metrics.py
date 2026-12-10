"""Shared ink-space proportions for Ligatureluurs.

The SVG generator constructs centerlines, then buffers them with a round
monoline pen. These are the intended *outer ink* dimensions, not the
centerline dimensions. The font builder uses the same SVG baseline.
"""

UPM = 1000
SVG_HEIGHT = 1000
INK_BASELINE = 780.0
CAP_HEIGHT = 750.0
X_HEIGHT = 500.0
REGULAR_STROKE = 90.0
X_TOP_INSET = 20.0

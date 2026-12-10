"""Composable centerline grammar for the lowercase stem family.

Coordinates are in the SVG design frame (positive y down). Roles and
endpoints are retained until the round pen is applied. These are construction
data, not a catalog of approved ligatures.
"""
from dataclasses import dataclass
from math import hypot

Point = tuple[float, float]
KAPPA = 0.5522847498307936


@dataclass(frozen=True)
class Stroke:
    role: str
    points: tuple[Point, ...]

    def transformed(self, transform):
        return Stroke(self.role, tuple(transform(p) for p in self.points))

    def record(self):
        def direction(a, b):
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = hypot(dx, dy)
            return [dx / length, dy / length] if length else [0, 0]
        return {
            "role": self.role,
            "points": self.points,
            "start": self.points[0],
            "end": self.points[-1],
            "start_direction": direction(self.points[0], self.points[1]),
            "end_direction": direction(self.points[-2], self.points[-1]),
        }


@dataclass(frozen=True)
class Skeleton:
    # Each chain is a continuous path. Separate chains may share strokes or
    # junctions; they are united only when rendering with the pen.
    chains: tuple[tuple[Stroke, ...], ...]
    dots: tuple[tuple[Point, float], ...] = ()

    def transformed(self, transform):
        return Skeleton(tuple(tuple(s.transformed(transform) for s in chain)
                              for chain in self.chains),
                        tuple((transform(center), radius) for center, radius in self.dots))

    def extend(self, *strokes):
        return Skeleton(self.chains + tuple((s,) for s in strokes), self.dots)

    def paths(self):
        for chain in self.chains:
            points = list(chain[0].points)
            for stroke in chain[1:]:
                if hypot(points[-1][0] - stroke.points[0][0],
                         points[-1][1] - stroke.points[0][1]) > 1e-6:
                    raise ValueError("Discontinuous stroke chain")
                points.extend(stroke.points[1:])
            yield points

    def record(self):
        return [[stroke.record() for stroke in chain] for chain in self.chains]


def segment(role, start, end):
    return Stroke(role, (start, end))


def turn(role, start, end, vertical_first, steps=90):
    """Elliptical quarter-turn approximation, with axial tangent endpoints."""
    x0, y0 = start
    x1, y1 = end
    dx, dy = x1 - x0, y1 - y0
    if vertical_first:
        p1, p2 = (x0, y0 + dy * KAPPA), (x1 - dx * KAPPA, y1)
    else:
        p1, p2 = (x0 + dx * KAPPA, y0), (x1, y1 - dy * KAPPA)
    points = []
    for i in range(steps):
        t = i / (steps - 1)
        u = 1 - t
        points.append(tuple(u**3*a + 3*u*u*t*b + 3*u*t*t*c + t**3*d
                            for a,b,c,d in zip(start,p1,p2,end)))
    return Stroke(role, tuple(points))


def stem_bays(left, top, base, bay=300.0, count=1,
              entry=50.0, run=175.0, drop=150.0):
    """One or more bays: straight beam across all but the final shoulder.

    Keep the internal posts and horizontal beams; only soften the outside
    entry corner. m is count=2, not two copies of n. More bays may be
    investigated for ligatures, but readability needs separate evaluation.
    """
    if count < 1:
        raise ValueError("At least one bay is required")
    height = base - top
    entry = min(entry, height / 4, bay / 4)
    drop = min(drop, height * .65)
    right = left + count * bay
    if entry + run >= count * bay:
        raise ValueError("Shoulder leaves no horizontal beam")
    chain = (
        segment("left-stem", (left, base), (left, top + entry)),
        turn("entry-turn", (left, top + entry), (left + entry, top), True),
        segment("beam", (left + entry, top), (right - run, top)),
        turn("shoulder", (right - run, top), (right, top + drop), False),
        segment("right-stem", (right, top + drop), (right, base)),
    )
    posts = tuple((segment("internal-stem", (left + i*bay, top),
                          (left + i*bay, base)),) for i in range(1, count))
    return Skeleton((chain,) + posts)


def open_shoulder(left, top, base, entry=50.0, beam=100.0,
                  run=100.0, drop=60.0):
    """r: same softened entry as n, with an open rounded terminal."""
    return Skeleton(((
        segment("left-stem", (left, base), (left, top + entry)),
        turn("entry-turn", (left, top + entry), (left + entry, top), True),
        segment("beam", (left + entry, top), (left + entry + beam, top)),
        turn("terminal-turn", (left + entry + beam, top),
             (left + entry + beam + run, top + drop), False),
    ),))


# Repeated beams are a deliberate stylistic ligature, even when nn
# resembles m. Keep the sequence identity in the font's GSUB table.
UPPER_BEAM = {"n": 1, "h": 1, "m": 2}
LOWER_BEAM = {"u": 1, "y": 1, "w": 2}


def stem_ligature_sequences():
    """First repertoire: same-direction pairs/triples and mixed pairs."""
    from itertools import product
    for family in (UPPER_BEAM, LOWER_BEAM):
        for length in (2, 3):
            for chars in product(family, repeat=length):
                yield "".join(chars)
    for a in UPPER_BEAM:
        for b in LOWER_BEAM:
            yield a + b
            yield b + a


def compose_stem_sequence(sequence, left, top, base, asc, desc,
                          bay=300.0, entry=50.0, run=175.0, drop=150.0):
    """Build continuous beams and shared posts from letter-level bay counts.

    Group adjacent letters of the same orientation into a single chain.
    At an orientation switch both paths meet on the same vertical post;
    their overlapping segments are united by the pen. Ascenders and
    descenders remain at the corresponding letter's boundary.
    """
    if not sequence or any(ch not in UPPER_BEAM and ch not in LOWER_BEAM
                           for ch in sequence):
        raise ValueError("Unsupported stem sequence")
    entry = min(entry, (base - top) / 4, bay / 4)
    chains = []
    offset = 0
    i = 0
    while i < len(sequence):
        upper = sequence[i] in UPPER_BEAM
        family = UPPER_BEAM if upper else LOWER_BEAM
        j = i
        while j < len(sequence) and sequence[j] in family:
            j += 1
        chars = sequence[i:j]
        count = sum(family[ch] for ch in chars)
        x0 = left + offset * bay
        x1 = x0 + count * bay
        skeleton = stem_bays(x0, top, base, bay, count, entry, run, drop)
        if not upper:
            skeleton = skeleton.transformed(
                lambda p: (x0 + x1 - p[0], top + base - p[1]))
        local = 0
        for ch in chars:
            if ch == "h":
                x = x0 + local * bay
                skeleton = skeleton.extend(segment("ascender", (x, asc),
                                                   (x, top + entry)))
            if ch == "y":
                x = x0 + (local + family[ch]) * bay
                skeleton = skeleton.extend(segment("descender", (x, base - entry),
                                                   (x, desc)))
            local += family[ch]
        chains.extend(skeleton.chains)
        offset += count
        i = j
    return Skeleton(tuple(chains)), offset


def crossbar_ligature_sequences():
    """All f/t pairs and triples, optionally terminating in i/l/h."""
    from itertools import product
    for length in (2, 3):
        for chars in product("ft", repeat=length):
            yield "".join(chars)
    for length in (1, 2):
        for chars in product("ft", repeat=length):
            for terminal in "ilh":
                yield "".join(chars) + terminal


def compose_crossbar_sequence(sequence, stems, left, cross_y,
                              pitch=350.0, cross_run=150.0):
    """Position stem skeletons and draw exactly one shared horizontal bar.

    Each source stem has its main post at x=0. Only the last f/t has a
    projecting terminal; i/l/h instead receive the bar at their main post.
    The pitch leaves room for the f hook without touching its neighbor.
    """
    if not sequence or any(ch not in "ft" for ch in sequence[:-1]) or sequence[-1] not in "ftilh":
        raise ValueError("Unsupported crossbar sequence")
    chains, dots = [], []
    for i, ch in enumerate(sequence):
        x = left + i * pitch
        placed = stems[ch].transformed(lambda p: (p[0] + x, p[1]))
        chains.extend(placed.chains)
        dots.extend(placed.dots)
    right = left + (len(sequence) - 1) * pitch
    if sequence[-1] in "ft":
        right += cross_run
    chains.append((segment("shared-crossbar", (left, cross_y), (right, cross_y)),))
    return Skeleton(tuple(chains), tuple(dots))

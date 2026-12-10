#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

from project_paths import repo_path
from stroke_grammar import (
    KAPPA, stem_bays, open_shoulder, segment,
    stem_ligature_sequences, compose_stem_sequence,
    Skeleton, turn, crossbar_ligature_sequences, compose_crossbar_sequence,
)
from typing import Dict, List, Tuple, Union

from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, MultiPolygon
from shapely.ops import unary_union

from ligatureluurs_metrics import (
    SVG_HEIGHT, INK_BASELINE, CAP_HEIGHT, X_HEIGHT, REGULAR_STROKE, X_TOP_INSET,
)

Geom = Union[Polygon, MultiPolygon]


# ----------------------------
# Global metrics + tuning knobs
# ----------------------------

@dataclass(frozen=True)
class Metrics:
    H: int = SVG_HEIGHT
    stroke: float = REGULAR_STROKE

    CAP_W: float = 700.0
    LC_W: float = 600.0

    # Centerline frame inset by the actual pen radius at every weight.
    # This leaves the ink baseline and reference H/x heights unchanged.
    @property
    def BASE(self) -> float:
        return INK_BASELINE - self.stroke / 2.0

    @property
    def CAP_TOP(self) -> float:
        return INK_BASELINE - CAP_HEIGHT + self.stroke / 2.0

    @property
    def XH(self) -> float:
        # Most lowercase stems start X_TOP_INSET below the optical frame.
        return X_HEIGHT - self.stroke + X_TOP_INSET

    @property
    def CAP_MID(self) -> float:
        return (self.CAP_TOP + self.BASE) / 2.0

    @property
    def X_TOP(self) -> float:
        return self.BASE - self.XH

    @property
    def X_MID(self) -> float:
        return (self.X_TOP + self.BASE) / 2.0

    @property
    def CAP_H(self) -> float:
        return self.BASE - self.CAP_TOP

    @property
    def DESC_END(self) -> float:
        return float(self.H - 30) - self.stroke / 2.0


@dataclass(frozen=True)
class Tune:
    CAP_INSET: float = 130.0
    DIGIT_INSET: float = 150.0
    LC_INSET: float = 110.0
    STEM_INSET: float = 40.0

    K: float = KAPPA  # standard cubic approximation of a quarter ellipse
    CURVE_STEPS: int = 90

    ARC_STEPS: int = 240
    ELLIPSE_ARC_STEPS: int = 260

    ROUND_WIDEN: float = 1.14
    DIGIT_OPTICAL: float = 0.96
    SAFE_MARGIN: float = 20.0

    # Lowercase construction ratios (relative to body or stroke).
    GRID: float = 25.0
    BAY: float = 300.0
    SHOULDER_RUN: float = 175.0
    SHOULDER_DROP: float = 150.0
    SHOULDER_ENTRY: float = 50.0
    ROUND_OVERSHOOT: float = 2.0
    DOT_DIAMETER: float = 1.10
    DOT_CLEARANCE: float = 0.75
    CROSSBAR_DROP: float = 50.0


T = Tune()


# ----------------------------
# Geometry helpers
# ----------------------------

def ellipse_point(cx: float, cy: float, rx: float, ry: float, deg: float) -> Tuple[float, float]:
    a = math.radians(deg)
    return (cx + math.cos(a) * rx, cy + math.sin(a) * ry)


def ellipse_arc_points(
    cx: float, cy: float, rx: float, ry: float,
    deg0: float, deg1: float,
    clockwise: bool,
    steps: int
) -> List[Tuple[float, float]]:
    d0 = float(deg0)
    d1 = float(deg1)

    if clockwise:
        while d1 > d0:
            d1 -= 360.0
    else:
        while d1 <= d0:
            d1 += 360.0

    pts: List[Tuple[float, float]] = []
    for i in range(steps):
        t = i / (steps - 1)
        deg = d0 + (d1 - d0) * t
        pts.append(ellipse_point(cx, cy, rx, ry, deg))
    return pts


def beam_serpent_points(
    cx: float, top: float, base: float,
    upper_rx: float, lower_rx: float, offset: float,
    terminal_run: float, middle_fraction: float = 0.5,
) -> List[Tuple[float, float]]:
    """Shared S/s skeleton: three beams and two tangent half-ellipses."""
    mid = top + (base - top) * middle_fraction
    upper = ellipse_arc_points(cx - offset, (top + mid) / 2.0,
                               upper_rx, (mid - top) / 2.0,
                               270.0, 90.0, clockwise=True, steps=260)
    lower = ellipse_arc_points(cx + offset, (mid + base) / 2.0,
                               lower_rx, (base - mid) / 2.0,
                               270.0, 90.0, clockwise=False, steps=260)
    return [(cx + terminal_run, top)] + upper + lower + [(cx - terminal_run, base)]


def beam_tail_points(x: float, start_y: float, bottom: float,
                     run: float, drop: float, end_x: float) -> List[Tuple[float, float]]:
    """Descending stem, smooth left turn, horizontal terminal beam."""
    return [(x, start_y)] + corner_v_to_h((x, bottom - drop), -run, drop) + [(end_x, bottom)]


def cubic_points(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    steps: int = 60
) -> List[Tuple[float, float]]:
    x0, y0 = p0
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3

    pts: List[Tuple[float, float]] = []
    for i in range(steps):
        t = i / (steps - 1)
        mt = 1.0 - t
        x = (mt**3) * x0 + 3 * (mt**2) * t * x1 + 3 * mt * (t**2) * x2 + (t**3) * x3
        y = (mt**3) * y0 + 3 * (mt**2) * t * y1 + 3 * mt * (t**2) * y2 + (t**3) * y3
        pts.append((x, y))
    return pts


def s_wiggle_points(
    xL: float, xR: float,
    yTop: float, yBase: float,
    amp: float = 0.46,
    taper: float = 1.7,
    steps: int = 260
) -> List[Tuple[float, float]]:
    """
    Retained for experimentation only; not used by default.
    """
    cx = (xL + xR) / 2.0
    w = (xR - xL)
    h = (yBase - yTop)

    A = (w / 2.0) * amp
    A = min(A, (w / 2.0) - 1.0)

    pts: List[Tuple[float, float]] = []
    for i in range(steps):
        t = i / (steps - 1)
        y = yTop + h * t
        env = math.sin(math.pi * t) ** taper
        x = cx + A * math.sin(2.0 * math.pi * t) * env
        pts.append((x, y))
    return pts


def norm(vx: float, vy: float) -> Tuple[float, float]:
    n = math.hypot(vx, vy)
    if n == 0:
        return (0.0, 0.0)
    return (vx / n, vy / n)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def safe_round_rx(W: float, pen_r: float, rx: float, safe_margin: float) -> float:
    return min(rx, (W / 2.0) - pen_r - safe_margin)


def corner_h_to_v(
    p0: Tuple[float, float],
    dx: float,
    dy: float,
    k: float = T.K,
    steps: int = T.CURVE_STEPS
) -> List[Tuple[float, float]]:
    x0, y0 = p0
    p3 = (x0 + dx, y0 + dy)
    c1 = (x0 + dx * k, y0)
    c2 = (p3[0], p3[1] - dy * k)
    return cubic_points(p0, c1, c2, p3, steps=steps)


def corner_v_to_h(
    p0: Tuple[float, float],
    dx: float,
    dy: float,
    k: float = T.K,
    steps: int = T.CURVE_STEPS
) -> List[Tuple[float, float]]:
    x0, y0 = p0
    p3 = (x0 + dx, y0 + dy)
    c1 = (x0, y0 + dy * k)
    c2 = (p3[0] - dx * k, p3[1])
    return cubic_points(p0, c1, c2, p3, steps=steps)


# ----------------------------
# S construction
# ----------------------------

def cubic_chain_points(
    p0: Tuple[float, float],
    segments: List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]],
    steps: int = 72,
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = [p0]
    cur = p0
    for c1, c2, p3 in segments:
        seg = cubic_points(cur, c1, c2, p3, steps=steps)
        pts += seg[1:]
        cur = p3
    return pts


S_CAP_SPEC = {
    "start": (0.965, 0.086),
    "segments": [
        ((0.848, 0.004), (0.649, 0.000), (0.461, 0.044)),
        ((0.251, 0.095), (0.157, 0.260), (0.286, 0.378)),
        ((0.415, 0.494), (0.696, 0.494), (0.859, 0.567)),
        ((1.000, 0.629), (0.988, 0.781), (0.848, 0.878)),
        ((0.707, 0.973), (0.485, 1.000), (0.281, 0.962)),
        ((0.169, 0.940), (0.070, 0.896), (0.000, 0.841)),
    ],
}

S_LC_SPEC = {
    # Tangents agree at every join; the skeleton remains deliberately organic.
    "start": (0.95, 0.12),
    "segments": [
        ((0.80, 0.015), (0.57, -0.015), (0.39, 0.06)),
        ((0.21, 0.135), (0.16, 0.285), (0.31, 0.38)),
        ((0.46, 0.475), (0.68, 0.49), (0.80, 0.58)),
        ((0.92, 0.67), (0.94, 0.80), (0.79, 0.89)),
        ((0.64, 0.98), (0.40, 1.02), (0.22, 0.94)),
        ((0.13, 0.90), (0.055, 0.85), (0.00, 0.79)),
    ],
}

def s_from_spec(
    spec: dict,
    xL: float, xR: float,
    yTop: float, yBase: float,
    steps: int = 72,
) -> List[Tuple[float, float]]:
    def P(pt: Tuple[float, float]) -> Tuple[float, float]:
        x, y = pt
        return (
            xL + (xR - xL) * x,
            yTop + (yBase - yTop) * y,
        )

    p0 = P(spec["start"])
    segments = [(P(c1), P(c2), P(p3)) for c1, c2, p3 in spec["segments"]]
    return cubic_chain_points(p0, segments, steps=steps)


# ----------------------------
# Stroke pen
# ----------------------------

class Mono:
    def __init__(self, stroke: float, resolution: int = 64):
        self.stroke = float(stroke)
        self.r = self.stroke / 2.0
        self.res = int(resolution)

    def _fix(self, g: Geom) -> Geom:
        try:
            gg = g.buffer(0)
            return gg if not gg.is_empty else g
        except Exception:
            return g

    def union(self, *parts: Geom) -> Geom:
        ps = [p for p in parts if p is not None and not p.is_empty]
        if not ps:
            return Polygon()
        return self._fix(unary_union(ps))

    def line(self, pts: List[Tuple[float, float]]) -> Geom:
        return self._fix(LineString(pts).buffer(self.r, cap_style=1, join_style=1, resolution=self.res))

    def vline(self, x: float, y0: float, y1: float) -> Geom:
        return self.line([(x, y0), (x, y1)])

    def hline(self, x0: float, x1: float, y: float) -> Geom:
        return self.line([(x0, y), (x1, y)])

    def arc(self, cx: float, cy: float, r: float, deg0: float, deg1: float, steps: int = 160) -> Geom:
        d0 = deg0 % 360.0
        d1 = deg1 % 360.0
        if d1 <= d0:
            d1 += 360.0
        pts: List[Tuple[float, float]] = []
        for i in range(steps):
            a = math.radians(d0 + (d1 - d0) * (i / (steps - 1)))
            pts.append((cx + math.cos(a) * r, cy + math.sin(a) * r))
        return self.line(pts)

    def ellipse_arc(self, cx: float, cy: float, rx: float, ry: float,
                    deg0: float, deg1: float, steps: int = 240) -> Geom:
        d0 = deg0 % 360.0
        d1 = deg1 % 360.0
        if d1 <= d0:
            d1 += 360.0
        pts: List[Tuple[float, float]] = []
        for i in range(steps):
            a = math.radians(d0 + (d1 - d0) * (i / (steps - 1)))
            pts.append((cx + math.cos(a) * rx, cy + math.sin(a) * ry))
        return self.line(pts)

    def ellipse_stroke(self, cx: float, cy: float, rx: float, ry: float) -> Geom:
        base = Point(cx, cy).buffer(1.0, resolution=self.res)
        ell = affinity.scale(base, xfact=rx, yfact=ry, origin=(cx, cy))
        return self._fix(ell.boundary.buffer(self.r, cap_style=1, join_style=1, resolution=self.res))

    def dot(self, cx: float, cy: float, radius: float) -> Geom:
        return Point(cx, cy).buffer(radius, resolution=self.res)


# ----------------------------
# SVG output
# ----------------------------

def fmt(x: float) -> str:
    return f"{x:.3f}"


def codepoint_filename(s: str) -> str:
    cps = [f"u{ord(ch):04x}" for ch in s]
    code = "_".join(cps)
    return f"character-{code}.svg"


def geom_to_svg_path(g: Geom) -> str:
    if g.is_empty:
        return ""
    polys: List[Polygon]
    if isinstance(g, Polygon):
        polys = [g]
    else:
        polys = [p for p in g.geoms if isinstance(p, Polygon)]

    def ring_to_path(coords) -> str:
        pts = list(coords)
        if len(pts) < 2:
            return ""
        return "M " + " L ".join(f"{fmt(x)} {fmt(y)}" for x, y in pts) + " Z"

    parts: List[str] = []
    for p in polys:
        parts.append(ring_to_path(p.exterior.coords))
        for hole in p.interiors:
            parts.append(ring_to_path(hole.coords))
    return " ".join(parts)


def write_svg(out_path: Path, width: float, m: Metrics, g: Geom) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    d = geom_to_svg_path(g)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {fmt(width)} {m.H}">\n'
        f'  <path d="{d}" fill="black" fill-rule="evenodd"/>\n'
        f'</svg>\n'
    )
    out_path.write_text(svg, encoding="utf-8")


# ----------------------------
# Shared “frames”
# ----------------------------

@dataclass(frozen=True)
class CapFrame:
    W: float
    xL: float
    xR: float
    cx: float
    yTop: float
    yBase: float
    yMid: float
    rx: float
    ry: float
    round_rx: float
    round_ry: float


@dataclass(frozen=True)
class DigitFrame:
    W: float
    xL: float
    xR: float
    cx: float
    yMid: float
    rx: float
    ry: float
    orx: float
    ory: float
    yTop: float
    yBase: float


@dataclass(frozen=True)
class LCFrame:
    W: float
    xL: float
    xR: float
    cx: float
    yBase: float
    yXTop: float
    yMid: float
    yAsc: float
    yDesc: float
    bowl_rx: float
    bowl_ry: float
    bowl_cx: float
    bowl_cy: float


def make_cap_frame(m: Metrics, pen: Mono) -> CapFrame:
    W = m.CAP_W
    xL, xR = T.CAP_INSET, W - T.CAP_INSET
    cx = W / 2.0
    yTop, yBase, yMid = m.CAP_TOP, m.BASE, m.CAP_MID
    rx = (xR - xL) / 2.0
    ry = (yBase - yTop) / 2.0

    round_rx = safe_round_rx(W, pen.r, rx * T.ROUND_WIDEN, T.SAFE_MARGIN)
    round_ry = ry
    return CapFrame(W, xL, xR, cx, yTop, yBase, yMid, rx, ry, round_rx, round_ry)


def make_digit_frame(m: Metrics) -> DigitFrame:
    W = m.CAP_W
    xL, xR = T.DIGIT_INSET, W - T.DIGIT_INSET
    cx = (xL + xR) / 2.0

    yCapTop = m.CAP_TOP
    yCapBase = m.BASE
    yMid = (yCapTop + yCapBase) / 2.0

    rx = (xR - xL) / 2.0
    ry = (yCapBase - yCapTop) / 2.0

    orx = rx * T.DIGIT_OPTICAL
    ory = ry * T.DIGIT_OPTICAL
    yTop = yMid - ory
    yBase = yMid + ory

    return DigitFrame(W, xL, xR, cx, yMid, rx, ry, orx, ory, yTop, yBase)


def make_lc_frame(m: Metrics) -> LCFrame:
    W = m.LC_W
    xL, xR = T.LC_INSET, W - T.LC_INSET
    cx = W / 2.0

    yBase = m.BASE
    yXTop = m.X_TOP
    yMid = m.X_MID
    yAsc = m.CAP_TOP
    yDesc = m.DESC_END

    bowl_rx = (xR - xL) * 0.42
    # The round family shares the same body frame and a slight optical
    # overshoot, symmetric about the center of the lowercase ink body.
    body_top = yXTop + X_TOP_INSET
    bowl_ry = (yBase - body_top) / 2.0 + T.ROUND_OVERSHOOT
    bowl_cx = cx
    bowl_cy = (body_top + yBase) / 2.0

    return LCFrame(W, xL, xR, cx, yBase, yXTop, yMid, yAsc, yDesc, bowl_rx, bowl_ry, bowl_cx, bowl_cy)


def stem_bowl(
    pen: Mono,
    stem_x: float,
    top_y: float,
    bot_y: float,
    side: str,
    stem_top: float,
    stem_bot: float,
    bowl_rx: float,
    overlap: float = 10.0,
) -> Geom:
    cy = (top_y + bot_y) / 2.0
    by = (bot_y - top_y) / 2.0

    if side == "right":
        cx0 = stem_x + bowl_rx - overlap
        arc = pen.ellipse_arc(cx0, cy, bowl_rx, by, 270.0, 90.0, steps=T.ELLIPSE_ARC_STEPS)
        top_conn = pen.hline(stem_x, cx0, top_y)
        bot_conn = pen.hline(cx0, stem_x, bot_y)
    else:
        cx0 = stem_x - bowl_rx + overlap
        arc = pen.ellipse_arc(cx0, cy, bowl_rx, by, 90.0, 270.0, steps=T.ELLIPSE_ARC_STEPS)
        top_conn = pen.hline(cx0, stem_x, top_y)
        bot_conn = pen.hline(stem_x, cx0, bot_y)

    stem = pen.vline(stem_x, stem_top, stem_bot)
    return pen.union(stem, top_conn, arc, bot_conn)


# ----------------------------
# Uppercase
# ----------------------------

def build_uppercase(m: Metrics, pen: Mono) -> Dict[str, Tuple[Geom, float]]:
    f = make_cap_frame(m, pen)
    W = f.W
    xL, xR, cx = f.xL, f.xR, f.cx
    yTop, yBase, yMid = f.yTop, f.yBase, f.yMid

    CAP_RX = f.rx
    CAP_RY = f.ry
    ROUND_RX = f.round_rx
    ROUND_RY = f.round_ry

    glyphs: Dict[str, Tuple[Geom, float]] = {}

    rArch = (xR - xL) / 2.0
    yArch = yTop + rArch
    yBar = yMid + 40.0
    glyphs["A"] = (pen.union(
        pen.vline(xL, yBase, yArch),
        pen.arc(cx, yArch, rArch, 180.0, 360.0, steps=180),
        pen.vline(xR, yArch, yBase),
        pen.hline(xL, xR, yBar),
    ), W)

    bowl_r = (yMid - yTop) / 2.0
    xFlat = 375.0
    glyphs["B"] = (pen.union(
        pen.vline(xL, yTop, yBase),
        pen.hline(xL, xFlat, yTop),
        pen.arc(xFlat, yTop + bowl_r, bowl_r, 270.0, 90.0, steps=150),
        pen.hline(xFlat, xL, yMid),
        pen.hline(xL, xFlat, yMid),
        pen.arc(xFlat, yMid + bowl_r, bowl_r, 270.0, 90.0, steps=150),
        pen.hline(xFlat, xL, yBase),
    ), W)

    glyphs["C"] = (pen.ellipse_arc(cx, yMid, ROUND_RX, ROUND_RY, 45.0, 315.0, steps=280), W)

    xJoin = cx
    glyphs["D"] = (pen.union(
        pen.vline(xL, yTop, yBase),
        pen.hline(xL, xJoin, yTop),
        pen.ellipse_arc(xJoin, yMid, xR - xJoin, CAP_RY, 270.0, 90.0, steps=240),
        pen.hline(xJoin, xL, yBase),
    ), W)

    glyphs["E"] = (pen.union(
        pen.vline(xL, yTop, yBase),
        pen.hline(xL, xR, yTop),
        pen.hline(xL, xR - 50, yMid),
        pen.hline(xL, xR, yBase),
    ), W)

    glyphs["F"] = (pen.union(
        pen.vline(xL, yTop, yBase),
        pen.hline(xL, xR, yTop),
        pen.hline(xL, xR - 70, yMid),
    ), W)

    g_a0 = 300.0
    g_a1 = 60.0
    G_RX = ROUND_RX
    G_RY = ROUND_RY

    g_end_y = yMid + 110.0
    g_end_sin = (g_end_y - yMid) / G_RY
    g_end_sin = clamp(g_end_sin, -1.0, 1.0)
    g_a2 = math.degrees(math.asin(g_end_sin))

    arc1_pts = ellipse_arc_points(cx, yMid, G_RX, G_RY, g_a0, g_a1, clockwise=True, steps=220)
    arc2_pts = ellipse_arc_points(cx, yMid, G_RX, G_RY, g_a1, g_a2, clockwise=True, steps=90)

    p0 = arc2_pts[-1]
    p3 = (cx + G_RX * 0.80, yMid)
    p4 = (cx + T.GRID, yMid)

    a = math.radians(g_a2)
    tvx, tvy = (math.sin(a) * G_RX, -math.cos(a) * G_RY)
    ux, uy = norm(tvx, tvy)

    tlen1 = G_RX * 0.28
    tlen2 = G_RX * 0.22

    p1 = (p0[0] + ux * tlen1, p0[1] + uy * tlen1)
    p2 = (p3[0] + tlen2, p3[1])

    bez_pts = cubic_points(p0, p1, p2, p3, steps=70)

    g_outer = pen.line(arc1_pts + arc2_pts[1:])
    g_join = pen.line(bez_pts)
    g_bar = pen.hline(p4[0], p3[0], yMid)
    glyphs["G"] = (pen.union(g_outer, g_join, g_bar), W)

    glyphs["H"] = (pen.union(
        pen.vline(xL, yTop, yBase),
        pen.vline(xR, yTop, yBase),
        pen.hline(xL, xR, yMid),
    ), W)

    # Symmetric beams distinguish I from the unadorned lowercase l
    # and the asymmetric numeral 1.
    i_half = 5 * T.GRID
    glyphs["I"] = (pen.union(pen.vline(cx, yTop, yBase),
                            pen.hline(cx - i_half, cx + i_half, yTop),
                            pen.hline(cx - i_half, cx + i_half, yBase)), W)

    # J shares the beam-tail construction with g and j.
    jx = xR - 3 * T.GRID
    glyphs["J"] = (pen.line(beam_tail_points(
        jx, yTop, yBase, 6 * T.GRID, 6 * T.GRID, xL + T.GRID)), W)

    glyphs["K"] = (pen.union(
        pen.vline(xL, yTop, yBase),
        pen.line([(xL, yMid), (xR, yTop)]),
        pen.line([(xL, yMid), (xR, yBase)]),
    ), W)

    glyphs["L"] = (pen.union(
        pen.vline(xL, yTop, yBase),
        pen.hline(xL, xR, yBase)
    ), W)

    MW_W = W + 120.0
    mxL = T.CAP_INSET
    mxR = MW_W - T.CAP_INSET
    mcx = MW_W / 2.0
    glyphs["M"] = (pen.union(
        pen.vline(mxL, yTop, yBase),
        pen.vline(mxR, yTop, yBase),
        pen.line([(mxL, yTop), (mcx, yMid), (mxR, yTop)]),
    ), MW_W)

    glyphs["N"] = (pen.union(
        pen.vline(xL, yTop, yBase),
        pen.vline(xR, yTop, yBase),
        pen.line([(xL, yTop), (xR, yBase)]),
    ), W)

    O = pen.ellipse_stroke(cx, yMid, ROUND_RX, ROUND_RY)
    glyphs["O"] = (O, W)

    glyphs["P"] = (pen.union(
        pen.vline(xL, yTop, yBase),
        pen.hline(xL, xFlat, yTop),
        pen.arc(xFlat, yTop + bowl_r, bowl_r, 270.0, 90.0, steps=150),
        pen.hline(xFlat, xL, yMid),
    ), W)

    q_tail = pen.line([
        (cx + ROUND_RX * 0.10, yMid + ROUND_RY * 0.38),
        (cx + ROUND_RX * 0.72, yMid + ROUND_RY * 0.96),
    ])
    glyphs["Q"] = (pen.union(O, q_tail), W)

    glyphs["R"] = (pen.union(
        glyphs["P"][0],
        pen.line([(xFlat, yMid), (xR, yBase)])
    ), W)

    # Same beam grammar as lowercase s, with a slightly smaller upper
    # bowl and full cap-height proportions. Keep the 2-unit overshoot.
    S_pts = beam_serpent_points(cx, yTop - T.ROUND_OVERSHOOT,
                                yBase + T.ROUND_OVERSHOOT,
                                7 * T.GRID, 8 * T.GRID,
                                1.5 * T.GRID, 7.5 * T.GRID,
                                middle_fraction=0.48)
    glyphs["S"] = (pen.line(S_pts), W)

    glyphs["T"] = (pen.union(
        pen.hline(xL, xR, yTop),
        pen.vline(cx, yTop, yBase)
    ), W)

    u_end = yBase - (xR - xL) / 2.0
    glyphs["U"] = (pen.union(
        pen.vline(xL, yTop, u_end),
        pen.arc(cx, u_end, (xR - xL) / 2.0, 0.0, 180.0, steps=180),
        pen.vline(xR, u_end, yTop),
    ), W)

    glyphs["V"] = (pen.line([(xL, yTop), (cx, yBase), (xR, yTop)]), W)

    WW_W = W + 120.0
    wxL = T.CAP_INSET
    wxR = WW_W - T.CAP_INSET
    wcx = WW_W / 2.0
    wq1 = wxL + (wxR - wxL) * 0.24
    wq3 = wxR - (wxR - wxL) * 0.24
    glyphs["W"] = (pen.line([
        (wxL, yTop),
        (wq1, yBase),
        (wcx, yMid),
        (wq3, yBase),
        (wxR, yTop),
    ]), WW_W)

    glyphs["X"] = (pen.union(
        pen.line([(xL, yTop), (xR, yBase)]),
        pen.line([(xR, yTop), (xL, yBase)])
    ), W)

    glyphs["Y"] = (pen.union(
        pen.line([(xL, yTop), (cx, yMid), (xR, yTop)]),
        pen.vline(cx, yMid, yBase)
    ), W)

    glyphs["Z"] = (pen.union(
        pen.hline(xL, xR, yTop),
        pen.line([(xR, yTop), (xL, yBase)]),
        pen.hline(xL, xR, yBase)
    ), W)

    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        glyphs.setdefault(ch, (Polygon(), W))

    return glyphs


# ----------------------------
# Digits
# ----------------------------

def build_digits(m: Metrics, pen: Mono) -> Dict[str, Tuple[Geom, float]]:
    f = make_digit_frame(m)
    W = f.W
    xL, xR, cx = f.xL, f.xR, f.cx
    yTop, yBase, yMid = f.yTop, f.yBase, f.yMid
    orx, ory = f.orx, f.ory

    glyphs: Dict[str, Tuple[Geom, float]] = {}

    # ------------------------------------------------------------------
    # Shared optical frame for all digits
    # ------------------------------------------------------------------
    yD_top = m.CAP_TOP
    yD_bot = m.BASE
    yD_mid = (yD_top + yD_bot) / 2.0
    hD = yD_bot - yD_top

    # Rounded digits need a little overshoot to look equal in height.
    round_overshoot = T.ROUND_OVERSHOOT
    yR_top = yD_top - round_overshoot
    yR_bot = yD_bot + round_overshoot
    yR_mid = (yR_top + yR_bot) / 2.0
    hR = yR_bot - yR_top

    xD_left = xL + orx * 0.04
    xD_right = xR - orx * 0.04
    wD = xD_right - xD_left

    # 0 ----------------------------------------------------------------
    rx0 = wD * 0.50
    ry0 = hR * 0.50
    glyphs["0"] = (pen.ellipse_stroke(cx, yR_mid, rx0, ry0), W)

    # 1 ----------------------------------------------------------------
    y1_top = yD_top
    y1_bot = yD_bot
    x1 = cx

    flag_len = wD * 0.24
    one_flag = pen.hline(x1 - flag_len, x1, y1_top)
    one_stem = pen.vline(x1, y1_top, y1_bot)

    base_half = max(flag_len * 1.02, wD * 0.18)
    one_base = pen.hline(x1 - base_half, x1 + base_half, y1_bot)
    glyphs["1"] = (pen.union(one_flag, one_stem, one_base), W)

    # 2 ----------------------------------------------------------------
    # Analytic tangent from upper ellipse to lower-left corner.
    # A deliberate angular turn leads into the horizontal base beam.
    two_cx = (xD_left + xD_right) / 2.0
    two_rx = wD / 2.0
    two_ry = hD * 0.24
    two_cy = yD_top + two_ry
    target = (xD_left, yD_bot)
    nx = (target[0] - two_cx) / two_rx
    ny = (target[1] - two_cy) / two_ry
    tangent = math.degrees(math.atan2(ny, nx) - math.acos(1.0 / math.hypot(nx, ny)))
    two_pts = ellipse_arc_points(two_cx, two_cy, two_rx, two_ry,
                                   205.0, 360.0 + tangent, clockwise=False, steps=260)
    two_pts += [target, (xD_right, yD_bot)]
    glyphs["2"] = (pen.line(two_pts), W)

    # 3 ----------------------------------------------------------------
    # Two right-facing elliptical bowls with common horizontal
    # attachment points (like B/P/5) and tangent corner terminals.
    three_mid = yD_mid - T.GRID / 2.0
    join = cx - T.GRID
    # A 45-degree arc terminal, not a short upright hook. It enters
    # the horizontal beam tangentially and leaves the bowl open.
    turn = 4 * T.GRID
    upper_corner = ellipse_arc_points(xD_left + turn, yD_top + turn,
                                       turn, turn, 225.0, 270.0,
                                       clockwise=False, steps=100)
    upper_arc = ellipse_arc_points(join, (yD_top + three_mid) / 2.0,
                                    xD_right - join - T.GRID / 2.0,
                                    (three_mid - yD_top) / 2.0,
                                    270.0, 90.0, clockwise=False, steps=260)
    lower_arc = ellipse_arc_points(join, (three_mid + yD_bot) / 2.0,
                                    xD_right - join, (yD_bot - three_mid) / 2.0,
                                    270.0, 90.0, clockwise=False, steps=260)
    lower_corner = ellipse_arc_points(xD_left + turn, yD_bot - turn,
                                       turn, turn, 90.0, 135.0,
                                       clockwise=False, steps=100)
    glyphs["3"] = (pen.union(
        pen.line(upper_corner + upper_arc),
        pen.line(lower_arc + lower_corner),
        pen.hline(xD_left + 2 * T.GRID, join, three_mid),
    ), W)

    # 4 ----------------------------------------------------------------
    # Increase the triangular counter rather than thinning its strokes.
    x4_stem = xR + T.GRID / 2.0
    y4_top = yD_top
    y4_cross = yD_mid + hD * 0.07
    x4_left = xL - T.GRID

    four_stem = pen.vline(x4_stem, y4_top, yD_bot)
    four_bar = pen.hline(x4_left, x4_stem, y4_cross)
    four_diag = pen.line([(x4_left, y4_cross), (x4_stem, y4_top)])
    glyphs["4"] = (pen.union(four_stem, four_bar, four_diag), W)

    # 5 ----------------------------------------------------------------
    y5_top = yD_top
    y5_mid = yD_top + hD * 0.45
    y5_bot = yD_bot

    x5_left = xL + orx * 0.11
    x5_right = xR - orx * 0.05

    cy5 = (y5_mid + y5_bot) / 2.0
    ry5 = (y5_bot - y5_mid) / 2.0

    bulge5 = ry5 * 0.92
    x5_join = x5_right - bulge5 * 0.92

    five_top = pen.hline(x5_left, x5_right, y5_top)
    five_left = pen.vline(x5_left, y5_top, y5_mid)
    five_mid = pen.hline(x5_left, x5_join, y5_mid)
    five_bot = pen.hline(x5_left, x5_join, y5_bot)

    five_loop = pen.line(
        ellipse_arc_points(x5_join, cy5, bulge5, ry5, 270.0, 90.0, clockwise=False, steps=260)
    )

    glyphs["5"] = (pen.union(five_top, five_left, five_mid, five_bot, five_loop), W)

    # 6 ----------------------------------------------------------------
    six_rx = wD * 0.48
    six_ry = hR * 0.285
    six_cx = cx + wD * 0.035
    six_cy = yR_bot - six_ry

    six_bowl = pen.ellipse_stroke(six_cx, six_cy, six_rx, six_ry)

    x_attach = six_cx - six_rx
    y_attach = six_cy

    y_arc = yR_top + six_ry
    six_stem = pen.vline(x_attach, y_arc, y_attach)

    ARC_END_DEG = 325.0
    six_top_arc = pen.ellipse_arc(
        six_cx, y_arc, six_rx, six_ry, 180.0, ARC_END_DEG, steps=240
    )

    glyphs["6"] = (pen.union(six_bowl, six_stem, six_top_arc), W)

    # 7 ----------------------------------------------------------------
    y7_top = yD_top
    seven_top = pen.hline(xD_left, xD_right, y7_top)
    seven_diag = pen.line([(xD_right, y7_top), (xL + orx * 0.20, yD_bot)])
    glyphs["7"] = (pen.union(seven_top, seven_diag), W)

    # 8 ----------------------------------------------------------------
    # More overlap between the outer strokes, but keep two separate counters.
    h8 = yR_bot - yR_top
    rx8_top = wD * 0.46
    ry8_top = h8 * 0.235
    rx8_bot = wD * 0.49
    ry8_bot = h8 * 0.265

    cy8_top = yR_top + ry8_top
    cy8_bot = yR_bot - ry8_bot

    eight = pen.union(
        pen.ellipse_stroke(cx, cy8_top, rx8_top, ry8_top),
        pen.ellipse_stroke(cx, cy8_bot, rx8_bot, ry8_bot),
    )
    glyphs["8"] = (eight, W)

    # 9 ----------------------------------------------------------------
    g6, _ = glyphs["6"]
    origin = (W / 2.0, yR_mid)
    g9 = affinity.rotate(g6, 180.0, origin=origin)
    glyphs["9"] = (g9, W)

    for ch in "0123456789":
        glyphs.setdefault(ch, (Polygon(), W))

    return glyphs


# ----------------------------
# Lowercase
# ----------------------------

def build_stem_grammar(m: Metrics):
    """Retain the source strokes of related letters before buffering."""
    f = make_lc_frame(m)
    top, base = f.yXTop + X_TOP_INSET, f.yBase
    mid = (top + base) / 2.0
    W, cx, bay = f.W, f.cx, T.BAY
    left, right = cx - bay / 2.0, cx + bay / 2.0
    entry = min(T.SHOULDER_ENTRY, (base - top) / 4, bay / 4)

    def bays(count):
        return stem_bays(left, top, base, bay, count, entry,
                         T.SHOULDER_RUN, T.SHOULDER_DROP)

    def half_turn(shape, width):
        return shape.transformed(lambda p: (width - p[0], 2 * mid - p[1]))

    n = bays(1)
    u = half_turn(n, W)
    wide = W + bay
    mm = bays(2)
    return {
        "n": (n, W),
        "h": (n.extend(segment("ascender", (left, f.yAsc), (left, top + entry))), W),
        "u": (u, W),
        "y": (u.extend(segment("descender", (right, base - entry), (right, f.yDesc))), W),
        "m": (mm, wide),
        "w": (half_turn(mm, wide), wide),
        "r": (open_shoulder(left, top, base, entry=entry), W),
    }


def build_ligature_grammar(m: Metrics):
    """First compositional ligatures; widths follow the number of bays."""
    f = make_lc_frame(m)
    top, base = f.yXTop + X_TOP_INSET, f.yBase
    left = f.cx - T.BAY / 2.0
    result = {}
    for sequence in stem_ligature_sequences():
        skeleton, count = compose_stem_sequence(
            sequence, left, top, base, f.yAsc, f.yDesc,
            T.BAY, T.SHOULDER_ENTRY, T.SHOULDER_RUN, T.SHOULDER_DROP)
        result[sequence] = (skeleton, f.W + (count - 1) * T.BAY)
    # The crossbar family uses the same centerline machinery and pen.
    result.update(build_crossbar_ligatures(m))
    return result


def crossbar_stems(m: Metrics):
    """Unbarred stems, with main attachment post at x=0."""
    f = make_lc_frame(m)
    top, base, asc = f.yXTop + X_TOP_INSET, f.yBase, f.yAsc
    grid = T.GRID
    hook_y = asc + 5 * grid
    f_stem = Skeleton(((
        segment("stem", (0.0, base), (0.0, hook_y)),
        turn("hook-entry", (0.0, hook_y), (4 * grid, asc), True),
        turn("hook-exit", (4 * grid, asc), (8 * grid, asc + 4 * grid), False),
    ),))
    dot_r = m.stroke / 2 * T.DOT_DIAMETER
    dot_y = top - m.stroke / 2 - m.stroke * T.DOT_CLEARANCE - dot_r
    h, _ = build_stem_grammar(m)["h"]
    left = f.cx - T.BAY / 2
    return {
        "f": f_stem,
        "t": Skeleton(((segment("stem", (0.0, asc + 2 * grid), (0.0, base)),),)),
        "i": Skeleton(((segment("stem", (0.0, top), (0.0, base)),),),
                      (((0.0, dot_y), dot_r),)),
        "l": Skeleton(((segment("stem", (0.0, asc), (0.0, base)),),)),
        "h": h.transformed(lambda p: (p[0] - left, p[1])),
    }


def render_skeleton(pen: Mono, skeleton: Skeleton) -> Geom:
    return pen.union(*(pen.line(path) for path in skeleton.paths()),
                     *(pen.dot(x, y, radius) for (x, y), radius in skeleton.dots))


def build_crossbar_ligatures(m: Metrics):
    f = make_lc_frame(m)
    stems = crossbar_stems(m)
    left = f.cx - T.BAY / 2
    cross_y = f.yXTop + X_TOP_INSET + T.CROSSBAR_DROP
    pitch = 14 * T.GRID
    cross_run = 6 * T.GRID
    return {
        seq: (compose_crossbar_sequence(seq, stems, left, cross_y, pitch, cross_run),
              f.W + (len(seq) - 1) * pitch)
        for seq in crossbar_ligature_sequences()
    }


def build_lowercase(m: Metrics, pen: Mono) -> Dict[str, Tuple[Geom, float]]:
    """Construct the alphabet from a shared bay, bowl and attachment grid.

    Paths here are centerlines; buffer only after constructing the path.
    Reflection and rotation of ink geometry preserve the circular pen.
    """
    f = make_lc_frame(m)
    W, cx = f.W, f.cx
    rx, ry, bcX, bcY = f.bowl_rx, f.bowl_ry, f.bowl_cx, f.bowl_cy
    top = f.yXTop + X_TOP_INSET
    base, asc, desc = f.yBase, f.yAsc, f.yDesc
    mid = (top + base) / 2.0
    body_h = base - top
    grid, bay = T.GRID, T.BAY
    left, right = cx - bay / 2.0, cx + bay / 2.0
    cross_y = top + T.CROSSBAR_DROP
    dot_r = pen.r * T.DOT_DIAMETER
    dot_y = top - pen.r - pen.stroke * T.DOT_CLEARANCE - dot_r

    glyphs: Dict[str, Tuple[Geom, float]] = {}

    # Round family: the ellipse is a real shared primitive, not merely
    # a collection of similar-looking separately drawn curves.
    bowl = pen.ellipse_stroke(bcX, bcY, rx, ry)
    glyphs["o"] = (bowl, W)
    glyphs["c"] = (pen.ellipse_arc(bcX, bcY, rx, ry, 42.0, 318.0, steps=260), W)

    # e: optically wider variant of the o ellipse. Raise the bar
    # one grid unit to open the lower white space.
    e_rx = rx + grid
    e_bar_y = bcY - grid / 2.0
    a_start = math.degrees(math.asin((e_bar_y - bcY) / ry)) % 360.0
    bar_end = ellipse_point(bcX, bcY, e_rx, ry, a_start)
    bar_start = (bcX - (bar_end[0] - bcX), e_bar_y)
    arc_pts = ellipse_arc_points(bcX, bcY, e_rx, ry, a_start, 58.0,
                                 clockwise=True, steps=260)
    glyphs["e"] = (pen.line([bar_start, bar_end] + arc_pts[1:]), W)

    # a: retain the original one-sided, closed lower bowl and open
    # upper hook. Use the same bay span as n, with an explicit beam
    # at the top and the lower bowl meeting the right-hand stem.
    hook_drop = 4 * grid
    # Start the upper hook higher, leaving a larger entry aperture.
    a_start = (left + grid, top + 2 * grid)
    a_rise = corner_v_to_h(a_start, 4 * grid, -2 * grid)
    a_turn = corner_h_to_v((right - 5 * grid, top), 5 * grid, hook_drop)
    a_bar_y = mid - grid
    a_bowl_cx = cx
    a_bowl_cy = (base + a_bar_y) / 2.0
    a_bowl_pts = ellipse_arc_points(a_bowl_cx, a_bowl_cy, bay / 2.0,
                                    (base - a_bar_y) / 2.0,
                                    90.0, 270.0, clockwise=False, steps=180)
    a_pts = a_rise + a_turn + [(right, base), (a_bowl_cx, base)]
    a_pts += a_bowl_pts[1:] + [(right, a_bar_y)]
    glyphs["a"] = (pen.line(a_pts), W)

    # b/d/p/q: a D-like body with a short horizontal beam leading
    # into the elliptical bowl. Its centerline geometry is shared;
    # mirrored bodies get the appropriate stem extension.
    join = left + 4 * grid
    d_arc = ellipse_arc_points(join, mid, right - join, body_h / 2.0,
                               270.0, 90.0, clockwise=False, steps=240)
    left_body = pen.line([(left, base), (left, top), (join, top)]
                         + d_arc[1:] + [(left, base)])
    right_body = affinity.scale(left_body, xfact=-1, yfact=1, origin=(cx, mid))
    glyphs["b"] = (pen.union(left_body, pen.vline(left, asc, top)), W)
    glyphs["d"] = (pen.union(right_body, pen.vline(right, asc, top)), W)
    glyphs["p"] = (pen.union(left_body, pen.vline(left, base, desc)), W)
    glyphs["q"] = (pen.union(right_body, pen.vline(right, base, desc)), W)

    # g: the o bowl plus a descender that turns into a horizontal
    # beam, rather than a miniature semicircular hook.
    g_stem_x = bcX + rx
    # A slightly deeper turn distributes curvature over a longer arc.
    g_tail = beam_tail_points(g_stem_x, bcY, desc, 6 * grid,
                              4 * grid, bcX - rx * 0.8)
    glyphs["g"] = (pen.union(bowl, pen.line(g_tail)), W)

    # Retain actual centerline chains, their roles and junctions until
    # the final pen operation. m/w keep their signature straight beams.
    for ch, (skeleton, width) in build_stem_grammar(m).items():
        glyphs[ch] = (pen.union(*(pen.line(path) for path in skeleton.paths())), width)

    # f/t share the same source skeleton as their ligatures. The
    # standalone glyphs retain the original one-sided 150-unit beam.
    stems = crossbar_stems(m)
    for ch in "ft":
        skeleton = compose_crossbar_sequence(ch, stems, left + 4 * grid,
                                              cross_y, cross_run=6 * grid)
        glyphs[ch] = (render_skeleton(pen, skeleton), W)

    glyphs["i"] = (pen.union(pen.vline(cx, top, base), pen.dot(cx, dot_y, dot_r)), W)
    j_tail = beam_tail_points(cx, top, desc, 4 * grid, 4 * grid, cx - 6 * grid)
    glyphs["j"] = (pen.union(pen.line(j_tail), pen.dot(cx, dot_y, dot_r)), W)
    glyphs["l"] = (pen.vline(cx, asc, base), W)

    # Diagonals: use predictable shared endpoints on the body grid.
    glyphs["k"] = (pen.union(pen.vline(left, asc, base),
                            pen.line([(left, mid), (right, top)]),
                            pen.line([(left, mid), (right, base)])), W)
    diagonal_half = 7 * grid
    glyphs["v"] = (pen.line([(cx - diagonal_half, top), (cx, base),
                             (cx + diagonal_half, top)]), W)
    glyphs["x"] = (pen.union(pen.line([(left, top), (right, base)]),
                            pen.line([(right, top), (left, base)])), W)
    glyphs["z"] = (pen.line([(left, top), (right, top), (left, base),
                            (right, base)]), W)

    # Same beam-and-ellipse primitive as capital S.
    s_pts = beam_serpent_points(cx, top - T.ROUND_OVERSHOOT,
                                base + T.ROUND_OVERSHOOT,
                                5 * grid, 6 * grid, grid, 5 * grid)
    glyphs["s"] = (pen.line(s_pts), W)

    return glyphs


# ----------------------------
# Punctuation
# ----------------------------

def build_punctuation(m: Metrics, pen: Mono) -> Dict[str, Tuple[Geom, float]]:
    glyphs: Dict[str, Tuple[Geom, float]] = {}

    yTop = m.CAP_TOP
    yBase = m.BASE
    yCapMid = m.CAP_MID
    yXTop = m.X_TOP
    yXMid = m.X_MID

    dot_r = pen.r * 0.92

    period_y = INK_BASELINE - dot_r
    upper_dot_y = yXTop + 135.0

    W_SPACE = 320.0
    W_DOT = 260.0
    W_EXCL = 260.0
    W_APOS = 220.0
    W_QUOTE = 340.0
    W_DASH = 360.0
    W_EN_DASH = 500.0
    W_EM_DASH = 780.0
    W_SLASH = 420.0
    W_BRACKET = 300.0
    W_PAREN = 320.0
    W_QUEST = 520.0
    W_ELLIPSIS = 520.0
    W_CURLY_SINGLE = 230.0
    W_CURLY_DOUBLE = 360.0

    def right_single_curly_quote(cx: float, y0: float) -> Geom:
        pts = cubic_chain_points(
            (cx + 12.0, y0 + 48.0),
            [
                ((cx + 26.0, y0 + 92.0), (cx + 12.0, y0 + 150.0), (cx - 8.0, y0 + 186.0)),
                ((cx - 22.0, y0 + 214.0), (cx - 10.0, y0 + 154.0), (cx + 2.0, y0 + 118.0)),
            ],
            steps=56,
        )
        return pen.line(pts)

    def left_single_curly_quote(cx: float, y0: float) -> Geom:
        return affinity.scale(
            right_single_curly_quote(cx, y0),
            xfact=-1.0,
            yfact=1.0,
            origin=(cx, 0.0),
        )

    glyphs[" "] = (Polygon(), W_SPACE)

    cx = W_DOT / 2.0
    glyphs["."] = (pen.dot(cx, period_y, dot_r), W_DOT)

    comma_dot = pen.dot(cx, period_y, dot_r)
    comma_tail = pen.line([
        (cx + dot_r * 0.10, period_y + dot_r * 0.20),
        (cx - dot_r * 0.55, period_y + dot_r * 2.05),
    ])
    glyphs[","] = (pen.union(comma_dot, comma_tail), W_DOT)

    glyphs[":"] = (pen.union(
        pen.dot(cx, upper_dot_y, dot_r),
        pen.dot(cx, period_y, dot_r),
    ), W_DOT)

    semi_dot = pen.dot(cx, period_y, dot_r)
    semi_tail = pen.line([
        (cx + dot_r * 0.10, period_y + dot_r * 0.20),
        (cx - dot_r * 0.55, period_y + dot_r * 2.05),
    ])
    glyphs[";"] = (pen.union(
        pen.dot(cx, upper_dot_y, dot_r),
        semi_dot,
        semi_tail,
    ), W_DOT)

    cx = W_EXCL / 2.0
    excl_stem = pen.vline(cx, yTop + 70.0, yBase - 180.0)
    excl_dot = pen.dot(cx, period_y, dot_r)
    glyphs["!"] = (pen.union(excl_stem, excl_dot), W_EXCL)

    cx = W_QUEST / 2.0
    q0 = (150.0, yTop + 125.0)
    q_segments = [
        (
            (210.0, yTop + 35.0),
            (330.0, yTop + 20.0),
            (365.0, yTop + 120.0),
        ),
        (
            (400.0, yTop + 210.0),
            (300.0, yCapMid - 40.0),
            (cx,    yCapMid + 35.0),
        ),
    ]
    q_head_pts = cubic_chain_points(q0, q_segments, steps=84)
    q_head = pen.line(q_head_pts)
    q_stem = pen.vline(cx, yCapMid + 70.0, yCapMid + 150.0)
    q_dot = pen.dot(cx, period_y, dot_r)
    glyphs["?"] = (pen.union(q_head, q_stem, q_dot), W_QUEST)

    cx = W_APOS / 2.0
    apos = pen.line([
        (cx + 16.0, yTop + 55.0),
        (cx + 22.0, yTop + 102.0),
        (cx - 8.0,  yTop + 170.0),
    ])
    glyphs["'"] = (apos, W_APOS)

    q1 = pen.line([
        (118.0 + 16.0, yTop + 55.0),
        (118.0 + 22.0, yTop + 102.0),
        (118.0 - 8.0,  yTop + 170.0),
    ])
    q2 = pen.line([
        (222.0 + 16.0, yTop + 55.0),
        (222.0 + 22.0, yTop + 102.0),
        (222.0 - 8.0,  yTop + 170.0),
    ])
    glyphs["\""] = (pen.union(q1, q2), W_QUOTE)

    glyphs["-"] = (pen.hline(70.0, W_DASH - 70.0, yXMid), W_DASH)
    glyphs["–"] = (pen.hline(78.0, W_EN_DASH - 78.0, yXMid), W_EN_DASH)
    glyphs["—"] = (pen.hline(86.0, W_EM_DASH - 86.0, yXMid), W_EM_DASH)

    glyphs["/"] = (pen.line([
        (W_SLASH - 70.0, yTop + 55.0),
        (70.0,           yBase),
    ]), W_SLASH)

    glyphs["\\"] = (pen.line([
        (70.0,           yTop + 55.0),
        (W_SLASH - 70.0, yBase),
    ]), W_SLASH)

    par_rx = 92.0
    par_ry = ((yBase - yTop) / 2.0) - 8.0
    glyphs["("] = (
        pen.ellipse_arc(
            W_PAREN - 84.0, yCapMid, par_rx, par_ry,
            110.0, 250.0, steps=220
        ),
        W_PAREN
    )

    glyphs[")"] = (
        pen.ellipse_arc(
            84.0, yCapMid, par_rx, par_ry,
            290.0, 70.0, steps=220
        ),
        W_PAREN
    )

    bxL = 104.0
    arm = 92.0
    by0 = yTop + 40.0
    by1 = yBase
    glyphs["["] = (pen.union(
        pen.vline(bxL, by0, by1),
        pen.hline(bxL, bxL + arm, by0),
        pen.hline(bxL, bxL + arm, by1),
    ), W_BRACKET)

    bxR = W_BRACKET - 104.0
    glyphs["]"] = (pen.union(
        pen.vline(bxR, by0, by1),
        pen.hline(bxR - arm, bxR, by0),
        pen.hline(bxR - arm, bxR, by1),
    ), W_BRACKET)

    glyphs["…"] = (pen.union(
        pen.dot(110.0, period_y, dot_r),
        pen.dot(W_ELLIPSIS / 2.0, period_y, dot_r),
        pen.dot(W_ELLIPSIS - 110.0, period_y, dot_r),
    ), W_ELLIPSIS)

    glyphs["‘"] = (left_single_curly_quote(W_CURLY_SINGLE / 2.0, yTop), W_CURLY_SINGLE)
    glyphs["’"] = (right_single_curly_quote(W_CURLY_SINGLE / 2.0, yTop), W_CURLY_SINGLE)

    glyphs["“"] = (pen.union(
        left_single_curly_quote(118.0, yTop),
        left_single_curly_quote(242.0, yTop),
    ), W_CURLY_DOUBLE)

    glyphs["”"] = (pen.union(
        right_single_curly_quote(118.0, yTop),
        right_single_curly_quote(242.0, yTop),
    ), W_CURLY_DOUBLE)

    return glyphs


# ----------------------------
# Main
# ----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", type=str, default="", help="Generate only these characters (e.g. --chars n or --chars aen012)")
    ap.add_argument("--out", type=repo_path, default=repo_path("sketches"))
    ap.add_argument("--stroke", type=float, default=REGULAR_STROKE)
    ap.add_argument("--resolution", type=int, default=64)
    ap.add_argument("--no-ligatures", action="store_true",
                    help="Skip generating new ligature SVGs (does not delete existing files).")
    ap.add_argument("--grammar-out", type=repo_path, default=None,
                    help="Optional JSON export of the lowercase stem-family centerlines.")
    args = ap.parse_args()

    if not math.isfinite(args.stroke) or not 0 < args.stroke < X_HEIGHT:
        ap.error("stroke must be positive and smaller than the x-height")
    m = Metrics(stroke=args.stroke)
    pen = Mono(stroke=args.stroke, resolution=args.resolution)

    upper = build_uppercase(m, pen)
    lower = build_lowercase(m, pen)
    digits = build_digits(m, pen)
    punct = build_punctuation(m, pen)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    default_chars = (
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789"
        " !\"'(),-./:;?[]\\"
        "‘’“”…–—"
    )
    chars = args.chars or default_chars

    count = 0
    for ch in chars:
        if ch in upper:
            g, w = upper[ch]
        elif ch in lower:
            g, w = lower[ch]
        elif ch in digits:
            g, w = digits[ch]
        elif ch in punct:
            g, w = punct[ch]
        else:
            continue

        fname = codepoint_filename(ch)
        write_svg(out / fname, w, m, g)
        count += 1

    # A full build also emits sequence-named SVGs consumed by the font builder.
    # A partial --chars run intentionally changes only the selected glyphs.
    ligatures = build_ligature_grammar(m) if not args.no_ligatures and not args.chars else {}
    for sequence, (skeleton, width) in ligatures.items():
        g = render_skeleton(pen, skeleton)
        write_svg(out / codepoint_filename(sequence), width, m, g)

    print(f"Wrote {count} character SVGs and {len(ligatures)} ligature SVGs to: {out}")
    if args.grammar_out is not None:
        data = {
            "version": 1, "coordinate_system": "svg-y-down", "units_per_em": 1000,
            "stroke": args.stroke,
            "glyphs": {ch: {"width": width, "chains": skeleton.record()}
                       for ch, (skeleton, width) in build_stem_grammar(m).items()},
            "ligatures": {seq: {"width": width, "chains": skeleton.record(), "dots": skeleton.dots}
                          for seq, (skeleton, width) in ligatures.items()},
        }
        args.grammar_out.parent.mkdir(parents=True, exist_ok=True)
        args.grammar_out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote stroke grammar: {args.grammar_out}")


if __name__ == "__main__":
    main()
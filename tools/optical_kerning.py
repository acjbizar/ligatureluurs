"""Experimental contour-based optical spacing for static Regular.

Measure horizontal white space between opposing outer contours on scanlines.
Preserve existing sidebearings and GSUB; adjust only GPOS/SVG kerning.
"""
from statistics import median


def optical_pairs(cmap, contours, hmtx, existing, step=10, clearance=25,
                  target=135, max_tighten=150, max_loosen=40):
    from shapely.geometry import Polygon
    from shapely.affinity import translate

    def shape(paths):
        # Even-odd combination retains counters in these generated outlines.
        result = Polygon()
        for points in paths:
            if len(points) >= 3:
                result = result.symmetric_difference(Polygon(points).buffer(0))
        return result

    def profile(paths):
        edges = [(p, q) for pts in paths for p, q in zip(pts, pts[1:] + pts[:1])
                 if p[1] != q[1]]
        if not edges:
            return {}
        lo = min(min(p[1], q[1]) for p, q in edges)
        hi = max(max(p[1], q[1]) for p, q in edges)
        result = {}
        for y in range((lo // step) * step, hi + 1, step):
            xs = [p[0] + (q[0] - p[0]) * (y - p[1]) / (q[1] - p[1])
                  for p, q in edges if min(p[1], q[1]) <= y < max(p[1], q[1])]
            if xs:
                result[y] = (min(xs), max(xs))
        return result

    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    names = sorted({cmap[ord(c)] for c in chars if ord(c) in cmap
                    and contours.get(cmap[ord(c)])})
    profiles = {name: profile(contours[name]) for name in names}
    shapes = {name: shape(contours[name]) for name in names}
    plan = {(a, b): k for a, b, k in existing}
    report = []
    for a in names:
        for b in names:
            pa, pb = profiles[a], profiles[b]
            shared = pa.keys() & pb.keys()
            if len(shared) < 10:
                continue
            advance = hmtx[a][0]
            gaps = [advance + pb[y][0] - pa[y][1] for y in shared]
            # Median is robust to dots and long isolated terminals.
            gap = median(gaps)
            desired = round((target - gap) / 5) * 5
            k = max(-max_tighten, min(max_loosen, desired))
            # Scanlines provide a candidate, exact filled geometry rejects
            # collisions or near-collisions between sampled rows.
            k = max(k, int(clearance - min(gaps) + 0.999999))
            k = min(max_loosen, k)
            while k <= max_loosen:
                if shapes[a].distance(translate(shapes[b], xoff=advance + k)) >= clearance:
                    break
                k += 5
            if k > max_loosen:
                # Do not silently keep an unsafe experimental correction.
                # Preserve the unmodified advance if safe; otherwise leave
                # the previous pair for manual inspection.
                continue
            old = plan.get((a, b), 0)
            if abs(k) < 5:
                k = 0
            plan[(a, b)] = k
            report.append({"left": a, "right": b, "manual": old,
                           "optical": k, "median_gap": round(gap, 2),
                           "median_after": round(gap + k, 2)})
    return [(a, b, k) for (a, b), k in sorted(plan.items()) if k], report

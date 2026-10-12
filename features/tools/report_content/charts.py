"""Charts drawn from the repository data. Each function returns a ChartOut.

All geometry is computed here from the data. Colour follows the family (same colour
in every chart) and never carries meaning alone: rows have text labels, styles differ
(solid, light, hatched) and every chart has a data table.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .svg import (FAMILY_LABEL, FAMILY_ORDER, FAMILY_PREFIX, LEVEL_OF, Svg, esc, fam_cls, text_width)


@dataclass
class ChartOut:
    svg: str
    header: list[str]
    rows: list[list]
    minw: int = 640
    legend: str = ""
    extra: dict = field(default_factory=dict)


def _fmt(x, nd=3):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _legend_family(families=None) -> str:
    fams = families or FAMILY_ORDER
    items = "".join(f'<span class="fam fam-{FAMILY_PREFIX[f]}"><i></i>{FAMILY_LABEL[f]}</span>' for f in fams)
    return f'<div class="legend" aria-label="Families">{items}</div>'


# ---------------------------------------------------------------------------------------- counts
def chart_counts(counts: dict[str, dict[str, int]]) -> ChartOut:
    """Rows of the ledger by family, split by status. counts[fam] = {ranker, interface, dropped}."""
    W, left, right = 760, 150, 200
    bar_h, gap, top = 22, 16, 78
    fams = [f for f in FAMILY_ORDER if f in counts]
    mx = max(sum(counts[f].values()) for f in fams)
    nice = int(math.ceil(mx / 25.0) * 25)
    plot_w = W - left - right
    H = top + len(fams) * (bar_h + gap) + 44
    s = Svg(W, H, "Ledger rows by family and status",
            "Horizontal bars, one per family. Each bar is split into ranker features, interface columns and dropped rows.",
            minw=620, label="counts")
    hatch = s.hatch_defs()
    sx = lambda v: left + v / nice * plot_w
    # legend
    lx = left
    s.rect(lx, 14, 14, 14, "gray"); s.text(lx + 20, 25, "Ranker feature (solid)", size=12); lx += 170
    s.rect(lx, 14, 14, 14, "gray", extra='fill-opacity=".4"'); s.text(lx + 20, 25, "Interface column (light)", size=12); lx += 175
    s.rect(lx, 14, 14, 14, "", extra=f'fill="{hatch}" stroke="currentColor" stroke-opacity=".4"'); s.text(lx + 20, 25, "Dropped row (hatched)", size=12)
    # column headers on the right
    cols = [W - 150, W - 95, W - 40]
    for x, h in zip(cols, ("ranker", "interface", "dropped")):
        s.text(x, top - 14, h, "t-muted", 11, "end")
    # grid and axis
    for v in range(0, nice + 1, 25):
        s.line(sx(v), top - 6, sx(v), top + len(fams) * (bar_h + gap) - gap + 6, "grid")
        s.text(sx(v), H - 22, str(v), "t-muted", 11, "middle")
    s.text(left + plot_w / 2, H - 6, "Rows in the ledger (features and columns)", "t-muted", 12, "middle")
    rows = []
    for i, f in enumerate(fams):
        y = top + i * (bar_h + gap)
        c = counts[f]
        s.text(left - 12, y + 11, FAMILY_LABEL[f], "t-strong", 13, "end", bold=True)
        s.text(left - 12, y + 25, f"{LEVEL_OF[f]} level", "t-muted", 11, "end")
        x = 0
        for key, style in (("ranker", "solid"), ("interface", "light"), ("dropped", "hatch")):
            n = c.get(key, 0)
            if n:
                w = sx(x + n) - sx(x)
                if style == "solid":
                    s.rect(sx(x), y, w - 2, bar_h, fam_cls(f), rx=3, extra=f'', tip=f'{FAMILY_LABEL[f]} {key}: {n}')
                elif style == "light":
                    s.rect(sx(x), y, w - 2, bar_h, fam_cls(f), rx=3, extra=f'fill-opacity=".4"', tip=f'{FAMILY_LABEL[f]} {key}: {n}')
                else:
                    s.rect(sx(x), y, w - 2, bar_h, "", rx=3, extra=f'fill="{hatch}" stroke="currentColor" stroke-opacity=".35"', tip=f'{FAMILY_LABEL[f]} {key}: {n}')
            x += n
        for cx, key in zip(cols, ("ranker", "interface", "dropped")):
            s.text(cx, y + 16, str(c.get(key, 0)), "t-strong", 13, "end")
        rows.append([FAMILY_LABEL[f], LEVEL_OF[f], c.get("ranker", 0), c.get("interface", 0), c.get("dropped", 0), sum(c.values())])
    s.line(left, top - 6, left, top + len(fams) * (bar_h + gap) - gap + 6, "axis")
    return ChartOut(s.render(), ["Family", "Level", "Ranker", "Interface", "Dropped", "All rows"], rows, 620)


# ---------------------------------------------------------------------------------------- AUC dots
def chart_auc_dots(audit, panels, fams=("f3_cf", "f4_pm", "f5_pl")) -> ChartOut:
    """Dot histogram. One dot is one pair feature. A tall bin wraps into neighbouring columns. panels = [(column, title)]."""
    W, left, right = 760, 120, 40
    plot_w = W - left - right
    nb = 50
    bw = plot_w / nb
    r = 2.7
    step = 6.0
    cap = 12
    row_h = cap * step + 26
    panel_h = 36 + len(fams) * row_h + 44
    H = 16 + len(panels) * panel_h
    s = Svg(W, H, "Within-molecule AUC of pair features against same-formula decoys",
            "Dot plots in two panels. Each dot is one pair feature. A dot far from 0.5 separates the true structure from "
            "same-formula decoys. The panel titles name the two leakage regimes.", minw=680, label="auc dots")
    rows = []
    y0 = 10
    sx = lambda v: left + v * plot_w
    for pcol, ptitle in panels:
        s.text(left, y0 + 14, ptitle, "t-strong", 13, "start", bold=True)
        base_y = y0 + 36
        for k, f in enumerate(fams):
            ytop = base_y + k * row_h
            ybase = ytop + row_h - 14
            sub = audit.loc[audit.family == f]
            names = sub.dropna(subset=[pcol]).sort_values(pcol)
            v = names[pcol].to_numpy()
            total = len(sub)
            s.text(left - 10, ybase - 4, FAMILY_LABEL[f], "t-strong", 12, "end", bold=True)
            s.text(left - 10, ybase + 9, f"{len(v)} of {total} features", "t-muted", 10, "end")
            s.line(left, ybase + 2, W - right, ybase + 2, "axis")
            counts = {}
            for nm, val in zip(names.feature, v):
                bi = int(min(max(int(val * nb), 0), nb - 1))
                j = counts.get(bi, 0)
                counts[bi] = j + 1
            seen = {}
            for nm, val in zip(names.feature, v):
                bi = int(min(max(int(val * nb), 0), nb - 1))
                j = seen.get(bi, 0)
                seen[bi] = j + 1
                ncol = (counts[bi] + cap - 1) // cap
                col, row = divmod(j, cap)
                cx = left + (bi + 0.5) * bw + (col - (ncol - 1) / 2) * (2 * r + 0.8)
                cy = ybase - r - 1 - row * step
                s.circle(cx, cy, r, fam_cls(f), tip=f"{nm}: AUC {val:.3f}")
            n_hi = int((v > 0.5).sum()); n_lo = int((v < 0.5).sum())
            rows.append([ptitle.split(":")[0], FAMILY_LABEL[f], len(v), total - len(v), n_lo, n_hi,
                         _fmt(float(np.median(v)) if len(v) else float("nan"))])
        ybot = base_y + len(fams) * row_h - 8
        s.line(sx(0.5), base_y - 10, sx(0.5), ybot + 4, "ref")
        for t_ in (0, 0.25, 0.5, 0.75, 1.0):
            s.line(sx(t_), ybot + 4, sx(t_), ybot + 9, "axis")
            s.text(sx(t_), ybot + 22, "0.5 = no signal" if t_ == 0.5 else f"{t_:g}", "t-muted", 11, "middle")
        s.text(left, ybot + 38, "lower is better", "t-muted", 11, "start")
        s.text(W - right, ybot + 38, "higher is better", "t-muted", 11, "end")
        y0 += panel_h
    return ChartOut(s.render(), ["Regime", "Family", "Features with an AUC", "Features without an AUC", "AUC below 0.5", "AUC above 0.5", "Median AUC"],
                    rows, 680)


# ---------------------------------------------------------------------------------------- strongest
def chart_strongest(panels) -> ChartOut:
    """panels = [(title, [(name, family, auc)])]. Bars start at 0.5 and run to the AUC."""
    W, left, right = 760, 230, 70
    plot_w = W - left - right
    bar_h, gap = 13, 8
    top0 = 40
    n_max = max(len(p[1]) for p in panels)
    panel_h = top0 + n_max * (bar_h + gap) + 40
    H = len(panels) * panel_h + 10
    s = Svg(W, H, "Strongest pair features against same-formula decoys",
            "Horizontal bars from 0.5 to each feature AUC, for the 12 strongest pair features in each of two regimes. "
            "Features that identify the truth by missing library rows are left out.", minw=680, label="strongest")
    sx = lambda v: left + v * plot_w
    rows = []
    y0 = 4
    for title, items in panels:
        s.text(10, y0 + 18, title, "t-strong", 13, "start", bold=True)
        top = y0 + top0
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            s.line(sx(t), top - 6, sx(t), top + len(items) * (bar_h + gap) - gap + 6, "grid" if t != 0.5 else "ref")
            s.text(sx(t), top + len(items) * (bar_h + gap) + 14, f"{t:g}", "t-muted", 11, "middle")
        for i, (name, fam, auc) in enumerate(items):
            y = top + i * (bar_h + gap)
            s.text(left - 10, y + 11, name, "t-strong mono", 12, "end")
            x1, x2 = sorted((sx(0.5), sx(auc)))
            s.rect(x1, y, max(x2 - x1, 1.5), bar_h, fam_cls(fam), rx=3, extra=f'', tip=f'{name}: AUC {auc:.3f}')
            if auc >= 0.5:
                s.text(sx(auc) + 6, y + 11, f"{auc:.3f}", "t-strong", 12, "start")
            else:
                s.text(sx(auc) - 6, y + 11, f"{auc:.3f}", "t-strong", 12, "end")
            rows.append([title.split(":")[0], i + 1, name, FAMILY_LABEL[fam], f"{auc:.3f}", "lower is better" if auc < 0.5 else "higher is better"])
        s.text(sx(0.5), top + len(items) * (bar_h + gap) + 30, "Within-molecule AUC against same-formula decoys", "t-muted", 11, "middle")
        y0 += panel_h
    return ChartOut(s.render(), ["Regime", "Rank", "Feature", "Family", "AUC", "Direction"], rows, 680)


# ---------------------------------------------------------------------------------------- coverage
def chart_coverage(bands: dict[str, list[int]], labels: list[str]) -> ChartOut:
    """bands[fam] = counts per coverage band, in the order of `labels` (high coverage first)."""
    W, left, right = 760, 150, 250
    bar_h, gap, top = 22, 16, 86
    fams = [f for f in FAMILY_ORDER if f in bands]
    mx = max(sum(bands[f]) for f in fams)
    nice = int(math.ceil(mx / 20.0) * 20)
    plot_w = W - left - right
    H = top + len(fams) * (bar_h + gap) + 44
    s = Svg(W, H, "Ranker features by coverage band",
            "Horizontal bars, one per family. Each bar is split into bands of coverage, the share of rows with a value.",
            minw=640, label="coverage")
    sx = lambda v: left + v / nice * plot_w
    ramp = ["r-5", "r-4", "r-2", "r-1"]
    lx = left
    for k, lab in enumerate(labels):
        s.rect(lx, 12, 14, 14, ramp[k], extra='stroke="currentColor" stroke-opacity=".25"')
        s.text(lx + 19, 24, lab, size=11)
        lx += 19 + text_width(lab, 11) + 16
    cols = [W - 236 + 58 * k for k in range(len(labels))]
    short = [l.replace(" or more", "+").replace(" to under ", "-").replace("under ", "<") for l in labels]
    for x, lab in zip(cols, short):
        s.text(x, top - 16, lab, "t-muted", 10.5, "start")
    for v in range(0, nice + 1, 20):
        s.line(sx(v), top - 6, sx(v), top + len(fams) * (bar_h + gap) - gap + 6, "grid")
        s.text(sx(v), H - 22, str(v), "t-muted", 11, "middle")
    s.text(left + plot_w / 2, H - 6, "Ranker features", "t-muted", 12, "middle")
    rows = []
    for i, f in enumerate(fams):
        y = top + i * (bar_h + gap)
        s.text(left - 12, y + 15, FAMILY_LABEL[f], "t-strong", 13, "end", bold=True)
        x = 0
        for k, n in enumerate(bands[f]):
            if n:
                s.rect(sx(x), y, sx(x + n) - sx(x) - 2, bar_h, ramp[k], rx=2,
                       extra=f'stroke="currentColor" stroke-opacity=".2"', tip=f'{FAMILY_LABEL[f]}, coverage {labels[k]}: {n}')
            x += n
        for cx, n in zip(cols, bands[f]):
            s.text(cx, y + 16, str(n), "t-strong", 12, "start")
        rows.append([FAMILY_LABEL[f]] + list(bands[f]) + [sum(bands[f])])
    return ChartOut(s.render(), ["Family"] + labels + ["All ranker features"], rows, 640)


# ---------------------------------------------------------------------------------------- gap
def chart_gap(groups) -> ChartOut:
    """Dumbbell chart. groups = [(title, fam, [(name, np_strength, e180_strength)])]."""
    W, left, right = 760, 215, 40
    plot_w = W - left - right
    row_h = 17
    top = 66
    lo, hi = 0.5, 1.0
    sx = lambda v: left + (v - lo) / (hi - lo) * plot_w
    nrows = sum(len(g[2]) for g in groups)
    H = top + nrows * row_h + len(groups) * 34 + 40
    s = Svg(W, H, "Strength of fragmentation and analog features, natural-product against Enveda-180 molecules",
            "Dumbbell chart. Each row is one feature. A circle marks natural-product molecules and a diamond marks Enveda-180 molecules. "
            "The diamond sits to the right of the circle for almost every feature.", minw=680, label="gap")
    # legend
    s.circle(left + 6, 18, 5, "f-qa ring"); s.text(left + 18, 22, "Natural-product molecules", size=12)
    s.add(f'<path d="M{left + 215},12 l6,6 l-6,6 l-6,-6 Z" class="f-qc ring"/>'); s.text(left + 228, 22, "Enveda-180 molecules", size=12)
    s.text(left, 44, "Strength = AUC folded so that 1.0 is perfect and 0.5 is no signal (same-formula decoys)", "t-muted", 11)
    y = top
    rows = []
    for title, fam, items in groups:
        s.text(10, y + 6, title, "t-strong", 12.5, "start", bold=True)
        y += 18
        gtop = y
        for i, (name, a, b) in enumerate(items):
            yy = y + i * row_h
            s.text(left - 8, yy + 4, name, "t-muted mono", 11, "end")
            s.line(sx(min(a, b)), yy, sx(max(a, b)), yy, "dash")
            s.circle(sx(a), yy, 4.2, "f-qa ring", extra=f'', tip=f'{name}, natural products: {a:.3f}')
            cx, cy = sx(b), yy
            s.add(f'<path d="M{cx:.1f},{cy - 5.2:.1f} l5.2,5.2 l-5.2,5.2 l-5.2,-5.2 Z" class="f-qc ring"><title>{esc(name)}, Enveda-180: {b:.3f}</title></path>')
            rows.append([FAMILY_LABEL[fam], name, f"{a:.3f}", f"{b:.3f}", f"{b - a:+.3f}"])
        y += len(items) * row_h + 8
        for t in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            s.line(sx(t), gtop - 8, sx(t), y - 12, "grid")
        for t in (0.5, 0.75, 1.0):
            s.text(sx(t), y + 2, f"{t:g}", "t-muted", 11, "middle")
        y += 16
    return ChartOut(s.render(), ["Family", "Feature", "Natural-product molecules", "Enveda-180 molecules", "Gap"], rows, 680)


# ---------------------------------------------------------------------------------------- electron
def chart_electron(bars, curve_mz, curve_ppm, tol_ppm, floor_mda, em_mda) -> ChartOut:
    """Two panels. A: bars of offsets in mDa. B: the ppm size of a constant shift against m/z."""
    import textwrap
    W = 760
    left, right = 290, 60
    bar_h, gap = 18, 18
    top = 46
    ha = top + len(bars) * (bar_h + gap) + 36
    hb_top = ha + 28
    hb = 250
    H = hb_top + hb + 30
    s = Svg(W, H, "The electron-mass offset",
            "Panel A: bars of measured positive-minus-negative offsets, all close to half a millidalton, next to the electron mass. "
            "Panel B: a fixed shift of that size expressed in ppm against m/z.", minw=680, label="electron")
    mx = 0.7
    pw = W - left - right
    sx = lambda v: left + v / mx * pw
    s.text(10, 18, "A. Offsets in millidalton (mDa)", "t-strong", 13, "start", bold=True)
    for t in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        s.line(sx(t), top - 6, sx(t), top + len(bars) * (bar_h + gap) - gap + 6, "grid")
        s.text(sx(t), top + len(bars) * (bar_h + gap) + 12, f"{t:g}", "t-muted", 11, "middle")
    rows = []
    for i, (label, val, kind) in enumerate(bars):
        y = top + i * (bar_h + gap)
        lines = textwrap.wrap(label, 38) or [label]
        y0 = y + bar_h / 2 + 4 - (len(lines) - 1) * 7
        for j, ln in enumerate(lines):
            s.text(left - 10, y0 + j * 14, ln, "t-strong" if kind == "ref" else "", 11.5, "end", bold=(kind == "ref"))
        cls = "f-qa" if kind != "ref" else "f-qc"
        s.rect(left, y, sx(val) - left, bar_h, cls, rx=3, tip=f"{label}: {val:.3f} mDa")
        s.text(sx(max(val, em_mda)) + 8, y + 13, f"{val:.3f}", "t-strong", 12, "start")
        rows.append([label, f"{val:.3f}", "reference constant" if kind == "ref" else "measured"])
    s.line(sx(em_mda), top - 10, sx(em_mda), top + len(bars) * (bar_h + gap) - gap + 6, "ref")
    # panel B
    s.text(10, hb_top - 10, "B. The same shift in ppm, by m/z", "t-strong", 13, "start", bold=True)
    bl, br, bt, bb = 70, W - 40, hb_top + 8, hb_top + hb - 30
    m0, m1 = min(curve_mz), max(curve_mz)
    xs = lambda m: bl + (m - m0) / (m1 - m0) * (br - bl)
    ymax = 12.0
    ys = lambda p: bb - p / ymax * (bb - bt)
    for p in (0, 2, 4, 6, 8, 10, 12):
        s.line(bl, ys(p), br, ys(p), "grid")
        s.text(bl - 8, ys(p) + 4, str(p), "t-muted", 11, "end")
    for m in (100, 200, 400, 600, 800, 1000):
        s.line(xs(m), bb, xs(m), bb + 5, "axis")
        s.text(xs(m), bb + 20, str(m), "t-muted", 11, "middle")
    s.line(bl, bb, br, bb, "axis")
    s.line(bl, bt, bl, bb, "axis")
    s.text((bl + br) / 2, bb + 38, "Fragment or precursor m/z", "t-muted", 12, "middle")
    s.text(14, (bt + bb) / 2, "Shift in ppm", "t-muted", 12, "middle", rotate=-90)
    pts = " ".join(f"{xs(m):.1f},{ys(p):.1f}" for m, p in zip(curve_mz, curve_ppm))
    s.add(f'<polyline points="{pts}" fill="none" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" class="s-qa"/>')
    s.line(bl, ys(tol_ppm), br, ys(tol_ppm), "dash")
    s.text(br - 4, ys(tol_ppm) - 6, f"Fragment tolerance {tol_ppm:g} ppm", "t-muted", 11, "end")
    return ChartOut(s.render(), ["Quantity", "Offset (mDa)", "Kind"], rows, 680,
                    extra={"curve": list(zip(curve_mz, curve_ppm))})


# ---------------------------------------------------------------------------------------- simple bars
def chart_bars(title, desc, items, xlabel, unit="", left=250, maxv=None, fam_color=False, minw=600) -> ChartOut:
    """Plain horizontal bars. items = [(label, value, tooltip)]. One series, so no legend."""
    W, right = 760, 70
    bar_h, gap, top = 18, 10, 14
    n = len(items)
    H = top + n * (bar_h + gap) + 46
    mx = maxv or max(v for _, v, *_ in items)
    pw = W - left - right
    sx = lambda v: left + v / mx * pw
    s = Svg(W, H, title, desc, minw=minw, label=title)
    step = _nice_step(mx)
    t = 0.0
    while t <= mx + 1e-9:
        s.line(sx(t), top - 4, sx(t), top + n * (bar_h + gap) - gap + 4, "grid")
        s.text(sx(t), top + n * (bar_h + gap) + 12, f"{t:g}", "t-muted", 11, "middle")
        t += step
    rows = []
    for i, it in enumerate(items):
        label, v = it[0], it[1]
        tip = it[2] if len(it) > 2 else f"{label}: {v}"
        y = top + i * (bar_h + gap)
        s.text(left - 10, y + 13, label, "", 12, "end")
        s.rect(left, y, max(sx(v) - left, 1.5), bar_h, "f-qa", rx=3, extra=f'', tip=f'{tip}')
        s.text(sx(v) + 6, y + 13, f"{v:g}{unit}", "t-strong", 12, "start")
        rows.append([label, f"{v:g}{unit}"])
    s.line(left, top - 4, left, top + n * (bar_h + gap) - gap + 4, "axis")
    s.text(left + pw / 2, H - 6, xlabel, "t-muted", 12, "middle")
    return ChartOut(s.render(), ["Item", "Value"], rows, minw)


def _nice_step(mx: float) -> float:
    raw = mx / 5
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


# ---------------------------------------------------------------------------------------- lift
def chart_lift(items, title, desc) -> ChartOut:
    """Dot plot on a log axis. items = [(label, lift_other, lift_tims or None)]. Lift = precision over base rate."""
    W, left, right = 760, 270, 40
    row_h, top = 17, 52
    n = len(items)
    H = top + n * row_h + 46
    lo, hi = 1.0, 1000.0
    pw = W - left - right
    sx = lambda v: left + (math.log10(max(v, lo)) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * pw
    s = Svg(W, H, title, desc, minw=680, label="lift")
    s.circle(left + 6, 16, 4.5, "f-qa ring"); s.text(left + 16, 20, "Other high-resolution instruments", size=12)
    s.add(f'<path d="M{left + 250},10 l5.5,5.5 l-5.5,5.5 l-5.5,-5.5 Z" class="f-qc ring"/>'); s.text(left + 262, 20, "timsTOF", size=12)
    for t in (1, 3, 10, 30, 100, 300, 1000):
        s.line(sx(t), top - 8, sx(t), top + n * row_h, "grid" if t != 1 else "ref")
        s.text(sx(t), top + n * row_h + 14, str(t), "t-muted", 11, "middle")
    s.text(left + pw / 2, H - 6, "Lift = precision divided by the base rate (log scale, 1 = chance)", "t-muted", 11, "middle")
    rows = []
    for i, (label, a, b) in enumerate(items):
        y = top + i * row_h
        s.text(left - 8, y + 4, label, "t-muted mono", 11, "end")
        if a is not None and not math.isnan(a):
            s.circle(sx(a), y, 4.2, "f-qa ring", extra=f'', tip=f'{label}, other instruments: lift {a:g}')
        if b is not None and not math.isnan(b):
            cx = sx(b)
            s.add(f'<path d="M{cx:.1f},{y - 5.2:.1f} l5.2,5.2 l-5.2,5.2 l-5.2,-5.2 Z" class="f-qc ring"><title>{esc(label)}, timsTOF: lift {b:g}</title></path>')
        rows.append([label, "" if a is None or math.isnan(a) else f"{a:g}", "" if b is None or math.isnan(b) else f"{b:g}"])
    return ChartOut(s.render(), ["Detector", "Lift, other instruments", "Lift, timsTOF"], rows, 680)

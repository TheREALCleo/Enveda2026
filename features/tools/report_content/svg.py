"""A tiny SVG writer with a bounds check on text, used by the charts and diagrams.

Colours come from CSS classes in page.py, so the drawings follow the light and dark
themes. Every drawing gets a title and a description for screen readers.
"""
from __future__ import annotations

import html
import itertools

_ids = itertools.count(1)
WARNINGS: list[str] = []


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def text_width(s: str, size: float = 12, bold: bool = False) -> float:
    """Rough width of a string in the system sans font (no font metrics are available)."""
    return len(s) * size * (0.60 if bold else 0.55)


class Svg:
    def __init__(self, w: int, h: int, title: str, desc: str, minw: int = 640, label: str = ""):
        self.w, self.h = w, h
        self.title, self.desc, self.minw = title, desc, minw
        self.label = label or title
        self.uid = f"svg{next(_ids)}"
        self.parts: list[str] = []
        self.defs: list[str] = []
        self.texts: list[tuple[float, float, float, str, str]] = []   # x, y, width, anchor, content

    # ------------------------------------------------------------------ primitives
    def add(self, s: str):
        self.parts.append(s)

    def _el(self, tag: str, attrs: str, tip=None):
        if tip:
            self.add(f"<{tag} {attrs}><title>{esc(tip)}</title></{tag}>")
        else:
            self.add(f"<{tag} {attrs}/>")

    def rect(self, x, y, w, h, cls="", rx=0, extra="", tip=None):
        if w < 0 or h < 0:
            return
        self._el("rect", f'x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}" {extra}', tip)

    def line(self, x1, y1, x2, y2, cls="axis"):
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}"/>')

    def path(self, d, cls="axis", extra=""):
        self.add(f'<path d="{d}" class="{cls}" {extra}/>')

    def circle(self, cx, cy, r, cls="", extra="", tip=None):
        self._el("circle", f'cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" class="{cls}" {extra}', tip)

    def text(self, x, y, s, cls="", size=12, anchor="start", bold=False, rotate=None, tip=None):
        s = str(s)
        w = text_width(s, size, bold)
        if not rotate:
            self.texts.append((x, y, w, anchor, s))
        rot = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate else ""
        weight = ' font-weight="650"' if bold else ""
        t = f"<title>{esc(tip)}</title>" if tip else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" class="{cls}"{weight}{rot}>{esc(s)}{t}</text>')

    def title_box(self, x, y, w, h, lines, cls="box", size=12, bold_first=True, rx=6):
        """A rounded box with centred lines of text."""
        self.rect(x, y, w, h, cls, rx=rx)
        n = len(lines)
        lh = size * 1.3
        y0 = y + h / 2 - (n - 1) * lh / 2 + size * 0.35
        for i, ln in enumerate(lines):
            self.text(x + w / 2, y0 + i * lh, ln, "t-strong" if (i == 0 and bold_first) else "", size, "middle", bold=(i == 0 and bold_first))

    def arrow(self, x1, y1, x2, y2, cls="arrow"):
        """A line with a small arrow head at (x2, y2)."""
        import math
        self.line(x1, y1, x2, y2, cls)
        ang = math.atan2(y2 - y1, x2 - x1)
        a = 7
        p1 = (x2 - a * math.cos(ang - 0.45), y2 - a * math.sin(ang - 0.45))
        p2 = (x2 - a * math.cos(ang + 0.45), y2 - a * math.sin(ang + 0.45))
        self.add(f'<path d="M{x2:.1f},{y2:.1f} L{p1[0]:.1f},{p1[1]:.1f} L{p2[0]:.1f},{p2[1]:.1f} Z" class="arrowhead"/>')

    def hatch_defs(self):
        self.defs.append('<pattern id="%s-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
                         '<rect width="6" height="6" class="gray" opacity=".35"/>'
                         '<line x1="0" y1="0" x2="0" y2="6" class="hatch-line"/></pattern>' % self.uid)
        return f"url(#{self.uid}-hatch)"

    # ------------------------------------------------------------------ output
    def check_bounds(self):
        for x, y, w, anchor, s in self.texts:
            x0 = x if anchor == "start" else (x - w / 2 if anchor == "middle" else x - w)
            x1 = x0 + w
            if x0 < -1 or x1 > self.w + 1 or y < 0 or y > self.h + 1:
                WARNINGS.append(f"{self.uid} '{self.label[:40]}': text '{s[:40]}' may leave the drawing "
                                f"(x {x0:.0f} to {x1:.0f} of {self.w}, y {y:.0f} of {self.h})")

    def render(self) -> str:
        self.check_bounds()
        defs = f"<defs>{''.join(self.defs)}</defs>" if self.defs else ""
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" role="img" '
                f'aria-labelledby="{self.uid}-t {self.uid}-d" style="--minw:{self.minw}px" preserveAspectRatio="xMidYMid meet">'
                f'<title id="{self.uid}-t">{esc(self.title)}</title><desc id="{self.uid}-d">{esc(self.desc)}</desc>'
                f"{defs}{''.join(self.parts)}</svg>")


FAMILY_ORDER = ["f1_qa", "f2_qc", "f3_cs", "f3_cf", "f4_pm", "f5_pl"]
FAMILY_PREFIX = {"f1_qa": "qa", "f2_qc": "qc", "f3_cs": "cs", "f3_cf": "cf", "f4_pm": "pm", "f5_pl": "pl"}
FAMILY_LABEL = {"f1_qa": "F1 qa_", "f2_qc": "F2 qc_", "f3_cs": "F3 cs_", "f3_cf": "F3 cf_", "f4_pm": "F4 pm_", "f5_pl": "F5 pl_"}
LEVEL_OF = {"f1_qa": "molecule", "f2_qc": "molecule", "f3_cs": "candidate", "f3_cf": "pair", "f4_pm": "pair", "f5_pl": "pair"}


def fam_cls(fam: str, kind: str = "f") -> str:
    return f"{kind}-{FAMILY_PREFIX[fam]}"

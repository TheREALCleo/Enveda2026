"""Content nodes. The narrative is written with these; each one renders HTML and registers its
text with the style checker (ste.py).

Text is written as a template. `{name}` is replaced by a fact (see sources.Facts). Digits may not
be typed into a template: the style checker rejects them, so that every number in the text has an
origin in a data file or a source document.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any

from .mdhtml import ext_only, inline

_ESC = html.escape


class Ctx:
    """State shared while the report renders."""

    def __init__(self, facts, ste):
        self.facts = facts
        self.ste = ste
        self.toc: list[tuple[int, str, str]] = []          # level, id, title
        self.ids: set[str] = set()
        self.figures = 0
        self.tables = 0
        self.part_title = ""

    def text(self, template: str, kind: str, where: str = "") -> str:
        """Expand facts, register for the checker, return inline HTML."""
        expanded = self.facts.expand(template)
        self.ste.add(kind, template, expanded, where or self.part_title)
        return inline(expanded)

    def unique(self, base: str) -> str:
        base = re.sub(r"[^a-z0-9-]+", "-", base.lower()).strip("-") or "x"
        cand, k = base, 1
        while cand in self.ids:
            k += 1
            cand = f"{base}-{k}"
        self.ids.add(cand)
        return cand


class Node:
    def render(self, ctx: Ctx) -> str:  # pragma: no cover
        raise NotImplementedError


@dataclass
class Raw(Node):
    """Pre-built HTML. Not checked."""
    html: str

    def render(self, ctx):
        return self.html


@dataclass
class MD:
    """A table cell made from source-document Markdown. Not checked."""
    text: str

    def html(self):
        return inline(self.text, ext_only)


@dataclass
class H(Node):
    level: int
    text: str
    id: str | None = None

    def render(self, ctx):
        hid = self.id or ctx.unique(re.sub(r"\{[^}]*\}", "", self.text))
        ctx.ids.add(hid)
        ctx.ste.add("head", self.text, ctx.facts.expand(self.text), ctx.part_title)
        shown = inline(ctx.facts.expand(self.text))
        if self.level <= 3:
            ctx.toc.append((self.level, hid, re.sub(r"<[^>]+>", "", shown)))
        return f'<h{self.level} id="{hid}">{shown}</h{self.level}>'


@dataclass
class P(Node):
    text: str
    cls: str = ""

    def render(self, ctx):
        c = f' class="{self.cls}"' if self.cls else ""
        return f"<p{c}>{ctx.text(self.text, 'desc')}</p>"


@dataclass
class UL(Node):
    items: list[str]
    ordered: bool = False
    kind: str = "item"

    def render(self, ctx):
        tag = "ol" if self.ordered else "ul"
        lis = "".join(f"<li>{ctx.text(i, self.kind)}</li>" for i in self.items)
        return f"<{tag}>{lis}</{tag}>"


def STEPS(items: list[str]) -> UL:
    return UL(items, ordered=True, kind="proc")


@dataclass
class DL(Node):
    pairs: list[tuple[str, str]]
    cls: str = "gloss"

    def render(self, ctx):
        out = [f'<dl class="{self.cls}">']
        for term, definition in self.pairs:
            out.append(f"<dt>{inline(term)}</dt><dd>{ctx.text(definition, 'item')}</dd>")
        out.append("</dl>")
        return "".join(out)


@dataclass
class Callout(Node):
    kind: str                       # note, warning, decision, limit
    paragraphs: list[str]
    title: str | None = None
    proc: bool = False

    def render(self, ctx):
        label = self.title or {"note": "Note", "warning": "Warning", "decision": "Decision for the owner",
                              "limit": "Limit", "source": "Source document"}[self.kind]
        body = "".join(f"<p>{ctx.text(t, 'proc' if self.proc else 'desc')}</p>" for t in self.paragraphs)
        return f'<div class="callout {self.kind}" role="note"><span class="tag">{_ESC(label)}</span>{body}</div>'


def NOTE(*ps, title=None):
    return Callout("note", list(ps), title)


def WARN(*ps, title=None):
    return Callout("warning", list(ps), title, proc=True)


def DECISION(*ps, title=None):
    return Callout("decision", list(ps), title)


def LIMIT(*ps, title=None):
    return Callout("limit", list(ps), title)


@dataclass
class Code(Node):
    text: str
    lang: str = ""

    def render(self, ctx):
        return f'<div class="codewrap"><pre><code>{_ESC(self.text)}</code></pre></div>'


@dataclass
class KPIs(Node):
    items: list[tuple[str, str]]       # (value text, label template)

    def render(self, ctx):
        out = ['<div class="kpis">']
        for v, lab in self.items:
            out.append(f'<div class="kpi"><b>{_ESC(ctx.facts.expand(v))}</b><span>{ctx.text(lab, "cell")}</span></div>')
        out.append("</div>")
        return "".join(out)


Cell = Any   # str template, Raw, MD, int, float


def _cell(ctx: Ctx, c: Cell, head: bool = False) -> tuple[str, str]:
    """Returns (html, extra css class)."""
    if isinstance(c, Raw):
        return c.html, ""
    if isinstance(c, MD):
        return c.html(), ""
    if isinstance(c, bool):
        return str(c), ""
    if isinstance(c, (int, float)):
        return (f"{c:,}" if isinstance(c, int) and abs(c) >= 1000 else (f"{c:g}" if isinstance(c, float) else str(c))), "num"
    return ctx.text(str(c), "cell"), ""


@dataclass
class Table(Node):
    header: list[Any]
    rows: list[list[Cell]]
    caption: str | None = None
    id: str | None = None
    first_col_strong: bool = False
    cls: str = ""
    filter_label: str | None = None      # adds a text filter box

    def render(self, ctx):
        ctx.tables += 1
        tid = self.id or ctx.unique(f"table-{ctx.tables}")
        ctx.ids.add(tid)
        head = []
        numeric = [bool(self.rows) and all(isinstance(r[j], (int, float)) and not isinstance(r[j], bool) for r in self.rows if j < len(r))
                   for j in range(len(self.header))]
        for j, h in enumerate(self.header):
            cl = ' class="num"' if numeric[j] else ""
            if isinstance(h, (Raw, MD)):
                head.append(f'<th scope="col"{cl}>{h.html if isinstance(h, Raw) else h.html()}</th>')
            else:
                head.append(f'<th scope="col"{cl}>{ctx.text(str(h), "cell")}</th>')
        body = []
        for r in self.rows:
            tds = []
            for j, c in enumerate(r):
                h, extra = _cell(ctx, c)
                cl = (extra + (" strong" if (self.first_col_strong and j == 0) else "")).strip()
                tds.append(f'<td class="{cl}">{h}</td>' if cl else f"<td>{h}</td>")
            body.append("<tr>" + "".join(tds) + "</tr>")
        cap = f"<caption>{ctx.text(self.caption, 'caption')}</caption>" if self.caption else ""
        filt = ""
        if self.filter_label:
            filt = (f'<div class="controls needs-js" hidden><label>{_ESC(self.filter_label)}'
                    f'<input type="search" id="{tid}-q" data-filter-for="{tid}" autocomplete="off"></label>'
                    f'<span class="fcount count-line"></span></div>')
        return (f'{filt}<div class="tablewrap"><table id="{tid}" class="{self.cls}">{cap}<thead><tr>{"".join(head)}</tr></thead>'
                f'<tbody>{"".join(body)}</tbody></table></div>')


@dataclass
class Fig(Node):
    chart: Any                       # ChartOut, or an SVG string for diagrams
    title: str                       # the point of the figure
    alt: str                         # text alternative
    note: str                        # data set, date, caveat
    id: str | None = None
    legend: str = ""
    header: list[str] | None = None
    rows: list[list] | None = None
    minw: int | None = None

    def render(self, ctx):
        ctx.figures += 1
        fid = self.id or ctx.unique(f"fig-{ctx.figures}")
        ctx.ids.add(fid)
        svg = self.chart if isinstance(self.chart, str) else self.chart.svg
        header = self.header if self.header is not None else (None if isinstance(self.chart, str) else self.chart.header)
        rows = self.rows if self.rows is not None else (None if isinstance(self.chart, str) else self.chart.rows)
        legend = self.legend or ("" if isinstance(self.chart, str) else self.chart.legend)
        alt = ctx.text(self.alt, "alt")
        alt_plain = re.sub(r"<[^>]+>", "", alt)
        svg = re.sub(r"<desc id=\"([^\"]+)\">.*?</desc>", lambda m: f'<desc id="{m.group(1)}">{_ESC(alt_plain)}</desc>', svg, count=1, flags=re.S)
        if self.minw:
            svg = re.sub(r'--minw:\d+px', f'--minw:{self.minw}px', svg, count=1)
        title = ctx.text(self.title, "caption")
        note = ctx.text(self.note, "desc")
        twin = ""
        if header and rows is not None:
            tb = Table([Raw(_ESC(h)) for h in header], [[("" if c is None else c) if not isinstance(c, str) else Raw(_ESC(c)) for c in r] for r in rows])
            twin = f'<details class="twin"><summary>Data table for this figure</summary>{tb.render(ctx)}</details>'
        return (f'<figure id="{fid}"><figcaption class="title">{title}</figcaption>{legend}'
                f'<div class="chart">{svg}</div><p class="fignote">{note}</p>{twin}</figure>')


@dataclass
class Section(Node):
    id: str
    title: str
    children: list[Node]
    lede: str | None = None
    group: str | None = None          # heading in the contents list above this section

    def render(self, ctx, number: int | None = None):
        ctx.part_title = self.title
        ctx.ids.add(self.id)
        ctx.ste.add("head", self.title, self.title, self.title)
        num = f'<span class="partno">{number}.</span> ' if number else ""
        ctx.toc.append((2, self.id, (f"{number}. " if number else "") + self.title))
        out = [f'<section id="{self.id}"><h2>{num}{inline(self.title)}</h2>']
        if self.lede:
            out.append(f'<p class="lede">{ctx.text(self.lede, "desc")}</p>')
        for ch in self.children:
            out.append(ch.render(ctx))
        out.append("</section>")
        return "".join(out)


def D(x) -> Raw:
    """A table cell that holds data (a formatted value or a name), not narrative. It is escaped and not checked."""
    return Raw(_ESC(str(x)))


def C(x) -> Raw:
    """A table cell with a code name."""
    return Raw(f"<code>{_ESC(str(x))}</code>")

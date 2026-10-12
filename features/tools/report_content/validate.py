"""Structural checks of the finished HTML. They stand in for a look at the page, which the build cannot do."""
from __future__ import annotations

import re
from collections import Counter
from html.parser import HTMLParser

VOID = {"meta", "br", "hr", "img", "input", "link", "col", "area", "base", "wbr", "source"}


class _P(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids: list[str] = []
        self.links: list[str] = []
        self.external: list[str] = []
        self.problems: list[str] = []
        self.stack: list[tuple[str, dict]] = []
        self.svgs: list[dict] = []
        self.tables: list[dict] = []
        self._svg_cur = None
        self.counts = Counter()
        self.text_len = 0
        self.headings: list[tuple[int, str]] = []
        self._in_h = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.counts[tag] += 1
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "a" and "href" in a:
            h = a["href"]
            if h.startswith("#"):
                self.links.append(h[1:])
            elif h.startswith(("http://", "https://")):
                self.external.append(h)
        elif tag in ("img", "iframe", "embed", "object", "video", "audio", "source", "link", "form"):
            self.problems.append(f"element <{tag}> is not allowed in a self-contained file")
        elif tag == "script" and "src" in a:
            self.problems.append("external script")
        for k in ("src", "data", "poster", "srcset"):
            if k in a and str(a[k]).startswith(("http://", "https://", "//")):
                self.problems.append(f"external reference in {k} of <{tag}>")
        if tag == "svg":
            self._svg_cur = {"viewbox": "viewbox" in a, "title": False, "desc": False, "role": a.get("role"), "labelledby": a.get("aria-labelledby")}
            self.svgs.append(self._svg_cur)
        if self._svg_cur is not None and tag in ("title", "desc") and len(self.stack) and self.stack[-1][0] == "svg":
            self._svg_cur[tag] = True
        if tag == "table":
            self.tables.append({"th": 0, "id": a.get("id", "")})
        if tag == "th" and self.tables:
            self.tables[-1]["th"] += 1
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._in_h = [int(tag[1]), ""]
        if tag not in VOID:
            self.stack.append((tag, a))

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if tag == "svg":
            self._svg_cur = None
        if self._in_h and tag.startswith("h") and len(tag) == 2:
            self.headings.append((self._in_h[0], self._in_h[1].strip()))
            self._in_h = None
        # pop to the matching tag
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                if i != len(self.stack) - 1:
                    skipped = [t for t, _ in self.stack[i + 1:] if t not in ("p", "li", "tr", "td", "th", "dd", "dt", "option", "tbody", "thead")]
                    if skipped:
                        self.problems.append(f"</{tag}> closes while <{'>, <'.join(skipped)}> is still open")
                del self.stack[i:]
                break
        else:
            self.problems.append(f"stray </{tag}>")

    def handle_data(self, data):
        self.text_len += len(data)
        if self._in_h is not None:
            self._in_h[1] += data


def validate(html_text: str) -> dict:
    p = _P()
    p.feed(html_text)
    p.close()
    problems = list(p.problems)
    dup = [k for k, v in Counter(p.ids).items() if v > 1]
    if dup:
        problems.append(f"duplicate ids: {dup[:10]}")
    idset = set(p.ids)
    missing = sorted({l for l in p.links if l and l not in idset})
    if missing:
        problems.append(f"internal links without a target ({len(missing)}): {missing[:10]}")
    for i, s in enumerate(p.svgs):
        if not s["viewbox"]:
            problems.append(f"svg {i}: no viewBox")
        if not (s["title"] and s["desc"]):
            problems.append(f"svg {i}: missing title or desc")
        if not s["labelledby"]:
            problems.append(f"svg {i}: no aria-labelledby")
    for t in p.tables:
        if t["th"] == 0:
            problems.append(f"table {t['id'] or '?'} has no header cells")
    if p.stack:
        problems.append(f"unclosed tags at end: {[t for t, _ in p.stack][:8]}")
    # outside the markup: nothing may load from the network
    css = "\n".join(re.findall(r"<style[^>]*>(.*?)</style>", html_text, flags=re.S))
    if re.search(r"@import|url\(\s*['\"]?(https?:)?//", css):
        problems.append("the style sheet loads something from the network")
    js = "\n".join(re.findall(r"<script[^>]*>(.*?)</script>", html_text, flags=re.S))
    if re.search(r"\bfetch\s*\(|XMLHttpRequest|importScripts|new WebSocket|sendBeacon", js):
        problems.append("the script may make a network request")
    # heading order: no jump of more than one level down
    last = 0
    for lv, tx in p.headings:
        if last and lv > last + 1:
            problems.append(f"heading level jumps from {last} to {lv} at '{tx[:50]}'")
        last = lv
    return {"problems": problems, "ids": len(p.ids), "links": len(p.links), "external": len(p.external),
            "svgs": len(p.svgs), "tables": len(p.tables), "counts": dict(p.counts), "headings": p.headings}


def leak_check(doc: str, repo) -> dict | None:
    """Look for rows of the competition data in the finished page. Needs the local, git-ignored sample files.

    Identifiers of molecules and spectra, and structure keys, must not appear. Textbook structures that the
    ledger uses as worked examples can match a training structure. They are counted and reported, not rejected.
    """
    d = repo / "data" / "fe_sample"
    if not (d / "query_labels.parquet").exists():
        return None
    import pyarrow.parquet as pq
    toks = {x for x in re.split(r"[\s<>\"'&;,]+", doc) if len(x) >= 8}
    allowed = {"WQZGKKKJIJFFOK"}               # the glucose key in the competition overview
    hard, info = [], []
    spec = (("query_labels", ["molecule_id", "inchikey14", "metric_key"], True), ("queries", ["molecule_id", "spectrum_id"], True),
            ("candidates", ["inchikey14", "cand_key"], True), ("query_labels", ["normalized_smiles"], False),
            ("candidates", ["smiles"], False))
    for fname, cols, is_hard in spec:
        try:
            tb = pq.read_table(d / f"{fname}.parquet", columns=cols)
        except Exception as e:          # a file can be missing or differ in a later run of the sample
            info.append(f"{fname}: not read ({type(e).__name__})")
            continue
        for c in cols:
            vals = {v for v in tb.column(c).to_pylist() if isinstance(v, str) and len(v) >= 8}
            hit = (vals & toks) - allowed
            (hard if is_hard else info).append(f"{fname}.{c}: {len(hit)} of {len(vals)} values appear" + (f", for example {sorted(hit)[:2]}" if hit and is_hard else ""))
    hard = [h for h in hard if not h.split(": ")[1].startswith("0 of")]
    return {"problems": hard, "info": info}

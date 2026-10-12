"""A small Markdown to HTML converter for the source-document appendices.

It handles what the repository documents use: ATX headings, paragraphs, bullet and
numbered lists (nested by indent), pipe tables, fenced code, inline code, bold,
italic, links and bare URLs. It is not a general Markdown library.

`convert(text, prefix, link_map, heading_shift)` returns HTML and the list of
headings it produced. `parse_tables(text)` returns the pipe tables of a document
as plain data, so the report can read numbers out of them at build time.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass

_ESC = html.escape


def slugify(text: str) -> str:
    """GitHub-style anchor: lower case, drop punctuation, spaces to dashes."""
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*\*|__", "", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = text.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    text = re.sub(r"\s", "-", text)
    return text


def ext_only(href: str):
    """Link policy for source text shown outside the appendices: keep web links, mark other links as dead text."""
    return href if href.startswith(("http://", "https://", "#app-")) else None


# --------------------------------------------------------------------------- inline

_CODE = re.compile(r"(`+)(.+?)\1", re.S)
_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", re.S)
_ITAL = re.compile(r"(?<![*\w])\*(?![\s*])([^*\n]+?)(?<![\s*])\*(?![*\w])")
_URL = re.compile(r"(?<![\"'(>=\w])(https?://[^\s<>()\"]+[^\s<>()\".,;:!?\]])")


def inline(text: str, link_map=None, in_table: bool = False) -> str:
    """Inline Markdown to HTML. `link_map(href)` may rewrite or reject a link target."""
    codes: list[str] = []

    def keep_code(m):
        codes.append(f"<code>{_ESC(m.group(2).strip() if m.group(2).strip() else m.group(2))}</code>")
        return f"\u0000{len(codes) - 1}\u0000"

    text = _CODE.sub(keep_code, text)
    text = _ESC(text, quote=False)
    links: list[str] = []

    def keep_link(m):
        label, href = m.group(1), html.unescape(m.group(2))
        label_html = _BOLD.sub(r"<strong>\1</strong>", label)
        label_html = _ITAL.sub(r"<em>\1</em>", label_html)
        new = link_map(href) if link_map else href
        if new is None:                       # target is not in this report: plain text
            links.append(f'<span class="deadlink" title="{_ESC(href)}">{label_html}</span>')
        elif new.startswith("#"):
            links.append(f'<a href="{_ESC(new)}">{label_html}</a>')
        else:
            links.append(f'<a href="{_ESC(new)}" rel="noopener noreferrer" target="_blank">{label_html}</a>')
        return f"\u0001{len(links) - 1}\u0001"

    text = _LINK.sub(keep_link, text)

    def keep_url(m):
        url = html.unescape(m.group(1))
        links.append(f'<a href="{_ESC(url)}" rel="noopener noreferrer" target="_blank">{_ESC(url)}</a>')
        return f"\u0001{len(links) - 1}\u0001"

    text = _URL.sub(keep_url, text)
    text = _BOLD.sub(r"<strong>\1</strong>", text)
    text = _ITAL.sub(r"<em>\1</em>", text)
    text = re.sub(r"\u0001(\d+)\u0001", lambda m: links[int(m.group(1))], text)
    text = re.sub(r"\u0000(\d+)\u0000", lambda m: codes[int(m.group(1))], text)
    return text


# --------------------------------------------------------------------------- tables

_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def split_row(line: str) -> list[str]:
    """Split a pipe-table row. Pipes inside code spans and escaped pipes stay in the cell."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells, cur, in_code, i = [], [], False, 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            cur.append("|")
            i += 2
            continue
        if ch == "`":
            in_code = not in_code
        if ch == "|" and not in_code:
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def _is_table_start(lines: list[str], i: int) -> bool:
    return (i + 1 < len(lines) and "|" in lines[i] and _SEP.match(lines[i + 1] or "") is not None
            and "-" in lines[i + 1])


def _align(sep_cells: list[str]) -> list[str]:
    out = []
    for c in sep_cells:
        c = c.strip()
        if c.startswith(":") and c.endswith(":"):
            out.append("center")
        elif c.endswith(":"):
            out.append("right")
        else:
            out.append("left")
    return out


def _fit(cells: list[str], n: int) -> list[str]:
    """Make a row exactly n cells. Extra cells (raw pipes in the last column) are merged back."""
    if len(cells) > n:
        cells = cells[: n - 1] + ["|".join(cells[n - 1:])]
    return cells + [""] * (n - len(cells))


def parse_tables(text: str) -> list[dict]:
    """All pipe tables of a document: header, rows (lists of plain cell text), heading above."""
    lines = text.split("\n")
    out, heading, i = [], "", 0
    in_fence = False
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("```"):
            in_fence = not in_fence
        elif not in_fence:
            hm = re.match(r"^(#{1,6})\s+(.*)$", ln)
            if hm:
                heading = hm.group(2).strip()
            elif _is_table_start(lines, i):
                head = split_row(lines[i])
                n = len(head)
                j = i + 2
                rows = []
                while j < len(lines) and lines[j].strip().startswith("|"):
                    rows.append(_fit(split_row(lines[j]), n))
                    j += 1
                out.append({"header": head, "rows": rows, "heading": heading, "line": i + 1})
                i = j
                continue
        i += 1
    return out


def plain(cell: str) -> str:
    """Cell text without Markdown marks."""
    cell = re.sub(r"`([^`]*)`", r"\1", cell)
    cell = re.sub(r"\*\*([^*]+)\*\*", r"\1", cell)
    cell = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cell)
    return cell.strip()


# --------------------------------------------------------------------------- blocks

_LIST_ITEM = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")


@dataclass
class Heading:
    level: int
    text: str
    id: str


def _render_list(items: list[dict], link_map) -> str:
    """items: dicts with indent, ordered, text (str), children handled by nesting here."""
    out: list[str] = []
    stack: list[tuple[int, str]] = []          # (indent, tag)
    for it in items:
        tag = "ol" if it["ordered"] else "ul"
        while stack and it["indent"] < stack[-1][0]:
            out.append(f"</li></{stack.pop()[1]}>")
        if stack and it["indent"] == stack[-1][0]:
            if stack[-1][1] != tag:             # list type changed at the same level
                out.append(f"</li></{stack.pop()[1]}>")
                stack.append((it["indent"], tag))
                out.append(f"<{tag}><li>")
            else:
                out.append("</li><li>")
        elif not stack or it["indent"] > stack[-1][0]:
            stack.append((it["indent"], tag))
            out.append(f"<{tag}><li>")
        out.append(inline(it["text"], link_map))
    while stack:
        out.append(f"</li></{stack.pop()[1]}>")
    return "".join(out)


def convert(text: str, prefix: str = "", link_map=None, heading_shift: int = 0,
            max_heading: int = 6) -> tuple[str, list[Heading]]:
    """Markdown to HTML. Heading ids are `prefix--slug`, made unique within the document."""
    lines = text.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    headings: list[Heading] = []
    seen: dict[str, int] = {}
    i, n = 0, len(lines)
    para: list[str] = []

    def flush_para():
        if para:
            out.append("<p>" + inline(" ".join(s.strip() for s in para), link_map) + "</p>")
            para.clear()

    while i < n:
        ln = lines[i]
        stripped = ln.strip()
        # fenced code
        fm = re.match(r"^(\s*)(`{3,}|~{3,})\s*([\w+-]*)\s*$", ln)
        if fm:
            flush_para()
            fence, lang = fm.group(2), fm.group(3)
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith(fence[:3]):
                buf.append(lines[i])
                i += 1
            i += 1
            cls = f' class="lang-{_ESC(lang)}"' if lang else ""
            out.append(f'<div class="codewrap"><pre{cls}><code>{_ESC(chr(10).join(buf))}</code></pre></div>')
            continue
        # heading
        hm = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", ln)
        if hm:
            flush_para()
            level = min(len(hm.group(1)) + heading_shift, max_heading)
            htext = hm.group(2)
            slug = slugify(htext) or "section"
            k = seen.get(slug, 0)
            seen[slug] = k + 1
            hid = f"{prefix}--{slug}" + (f"-{k}" if k else "") if prefix else slug
            headings.append(Heading(level, plain(htext), hid))
            out.append(f'<h{level} id="{_ESC(hid)}">{inline(htext, link_map)}</h{level}>')
            i += 1
            continue
        if not stripped:
            flush_para()
            i += 1
            continue
        # table
        if _is_table_start(lines, i):
            flush_para()
            head = split_row(lines[i])
            ncol = len(head)
            align = _align(split_row(lines[i + 1]))
            align = (align + ["left"] * ncol)[:ncol]
            j = i + 2
            body = []
            while j < n and lines[j].strip().startswith("|"):
                body.append(_fit(split_row(lines[j]), ncol))
                j += 1
            t = ['<div class="tablewrap"><table class="md"><thead><tr>']
            for c, a in zip(head, align):
                t.append(f'<th scope="col" class="a-{a}">{inline(c, link_map, True)}</th>')
            t.append("</tr></thead><tbody>")
            for row in body:
                t.append("<tr>")
                for c, a in zip(row, align):
                    t.append(f'<td class="a-{a}">{inline(c, link_map, True)}</td>')
                t.append("</tr>")
            t.append("</tbody></table></div>")
            out.append("".join(t))
            i = j
            continue
        # list
        if _LIST_ITEM.match(ln):
            flush_para()
            items: list[dict] = []
            while i < n:
                lm = _LIST_ITEM.match(lines[i])
                if lm:
                    indent = len(lm.group(1).expandtabs(4))
                    items.append({"indent": indent, "ordered": lm.group(2)[0].isdigit(), "text": lm.group(3)})
                    i += 1
                    continue
                if not lines[i].strip():
                    # blank line: the list goes on only if the next non-blank line is an item or indented text
                    k = i + 1
                    while k < n and not lines[k].strip():
                        k += 1
                    if k < n and (_LIST_ITEM.match(lines[k]) or lines[k].startswith("  ")) and not lines[k].lstrip().startswith("```"):
                        i = k
                        continue
                    break
                if lines[i].startswith("  ") and items and not _is_table_start(lines, i) and not lines[i].lstrip().startswith("```"):
                    items[-1]["text"] += " " + lines[i].strip()
                    i += 1
                    continue
                break
            out.append(_render_list(items, link_map))
            continue
        # paragraph text
        para.append(ln)
        i += 1
    flush_para()
    return "\n".join(out), headings

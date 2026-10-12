"""Part 13: the source documents in full, converted from Markdown at build time."""
from __future__ import annotations

import html
import posixpath

from . import mdhtml
from .nodes import Node, P, Raw, Section, Callout

_E = html.escape

GROUPS = [
    ("Experiment harness", ["exp_readme"]),
    ("Feature charter and logs", ["ledger_md", "loose_md", "claims_md", "open_issues"]),
    ("Family reports", ["f1", "f2", "f3cs", "f3cf", "f4", "f5"]),
    ("Earlier research (main checkout)", ["res_readme", "res_c1", "res_c2", "res_c3", "ext_data"]),
    ("Competition documents", ["agents", "competition", "main_competition", "data", "main_data", "discussion", "main_discussion"]),
]


def _location(inp, doc):
    """(root, path) of a document, for resolving relative links between documents."""
    if doc.key.startswith("main_"):
        return ("main", doc.rel.split("/", 1)[1])
    if doc.key in ("res_readme", "res_c1", "res_c2", "res_c3", "ext_data"):
        return ("main", doc.rel)
    return ("repo", doc.rel)


class Appendices(Node):
    def __init__(self, inp):
        self.inp = inp

    def plan(self):
        inp = self.inp
        order = []
        for gname, keys in GROUPS:
            ks = [k for k in keys if inp.has(k)]
            if ks:
                order.append((gname, ks))
        return order

    def render(self, ctx):
        inp = self.inp
        order = self.plan()
        keys = [k for _, ks in order for k in ks]
        num = {k: i + 1 for i, k in enumerate(keys)}
        # pass 1: heading ids of every document
        heads = {}
        for k in keys:
            _, hs = mdhtml.convert(inp.text(k), prefix=f"app-{k}", heading_shift=2)
            heads[k] = {h.id for h in hs}
        path_map = {}
        for k in keys:
            path_map[_location(inp, inp[k])] = k

        def make_link_map(k):
            root, rel = _location(inp, inp[k])
            base = posixpath.dirname(rel)

            def lm(href):
                if href.startswith(("http://", "https://")):
                    return href
                if href.startswith(("mailto:", "tel:")):
                    return None
                path, _, frag = href.partition("#")
                if not path:
                    cand = f"app-{k}--{frag}"
                    return f"#{cand}" if cand in heads[k] else None
                target = posixpath.normpath(posixpath.join(base, path))
                tk = path_map.get((root, target))
                if tk is None and root == "main":
                    tk = path_map.get(("repo", target))
                if tk is None and root == "repo":
                    pass
                if tk is None:
                    return None
                if frag:
                    cand = f"app-{tk}--{frag}"
                    return f"#{cand}" if cand in heads[tk] else f"#app-{tk}"
                return f"#app-{tk}"
            return lm

        out = ['<div class="noprint needs-js" hidden><button type="button" class="btn" data-expand="details.appendix" data-open="1">Open all appendices</button> '
               '<button type="button" class="btn" data-expand="details.appendix" data-open="0">Close all appendices</button></div>']
        for gname, ks in order:
            gid = ctx.unique("appgrp-" + gname)
            out.append(f'<h3 class="grp-h" id="{gid}">{_E(gname)}</h3>')
            ctx.toc.append((3, gid, gname))
            for k in ks:
                d = inp[k]
                body, hs = mdhtml.convert(d.text, prefix=f"app-{k}", link_map=make_link_map(k), heading_shift=2)
                kb = d.size / 1024
                banner = ctx.text("This is an unedited source document. It is not written to ASD-STE100. "
                                  "Its words, tense and sentence length follow its original authors.", "desc")
                extra = f" {ctx.text(d.note, 'desc')}" if d.note else ""
                ctx.ids.add(f"app-{k}")
                label = f"A{num[k]}"
                ctx.toc.append((4, f"app-{k}", f"{label}. {d.title}"))
                out.append(
                    f'<details class="appendix" id="app-{k}"><summary><span>{label}. {_E(d.title)}</span>'
                    f'<span class="meta">{_E(d.rel)} &middot; {kb:,.1f} KB &middot; SHA-256 {d.sha256[:16]}</span></summary>'
                    f'<div class="srcbanner"><b>Source document.</b> {banner}{extra}</div>'
                    f'<div class="appendix-body">{body}</div></details>')
        missing = [k for _, ks in GROUPS for k in ks if not inp.has(k)]
        if missing:
            names = ", ".join(inp[k].rel for k in missing)
            out.append(ctx.text(f"These source documents were not found at build time: `{names}`.", "desc").join(["<p>", "</p>"]))
        return "".join(out)


def build(R) -> Section:
    inp = R.inp
    kids = [
        P("This part holds the source documents in full. The generator reads each file and converts its Markdown to HTML. "
          "It does not shorten or edit the text. Each document is a folded box. Click the title to open it."),
        Callout("source", ["Other agents wrote the text in these boxes. It does not follow ASD-STE100. "
                           "Sentences can be long, and the words and tenses follow the original authors. "
                           "Links between documents point to the boxes on this page. A link to a file that is not in this report shows as dotted text."],
                title="Not written to the standard"),
        Appendices(inp),
    ]
    if not inp.research_dir:
        kids.insert(2, Callout("limit", ["The research folder was not found when this report was built. The appendices of the earlier research are missing. "
                                         "Run the generator again with the option --research-dir and the path of the research folder."],
                               title="Research files missing"))
    return Section("appendices", "Source documents in full", kids)

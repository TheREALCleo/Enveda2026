"""Build the feature-engineering report as one self-contained HTML file.

    python -m features.tools.build_report
    python -m features.tools.build_report --research-dir PATH --out docs/feature-engineering-report.html

The report is data. Tables, charts and every number in the text come from files in the repository
(and from the earlier research folder, which the generator finds by walking up the parent folders).
The narrative lives in features/tools/report_content/. The generator

  * reads and hashes every input,
  * registers the facts that the text quotes (a pattern that no longer matches stops the build),
  * renders the parts twice, so that the writing-standard statement can quote the checker,
  * runs a mechanical ASD-STE100 check on the narrative and stops on a hard violation,
  * checks the HTML structure (links, ids, SVG titles, table headers, no network reference),
  * writes docs/feature-engineering-report.html.
"""
from __future__ import annotations

import argparse
import datetime
import importlib
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from features.tools.report_content import (bundle, data as D, nodes, page, part_core, part_repro,  # noqa: E402
                                           sources, ste, svg, validate)

TITLE = "CASMI 2026 Feature Report"
BRAND = "Enveda CASMI 2026: research and feature engineering"
DESCRIPTION = ("What was researched and built for the Enveda CASMI 2026 competition: the feature ledger, its audit, "
               "the experiment harness, the sources and the limits.")

PART_MODULES = [
    "part_conclusions", "part_problem", "part_research", "part_organisation", "part_families", "part_findings",
    "part_audit", "part_sourcing", "part_chemistry", "part_harness", "part_limits",
    "part_features", "part_appendix", "part_repro",
]


def load_parts():
    mods = []
    for name in PART_MODULES:
        try:
            mods.append((name, importlib.import_module(f"features.tools.report_content.{name}")))
        except ModuleNotFoundError as e:
            if e.name and e.name.endswith(name):
                print(f"  (part {name} is not written yet; skipped)")
                continue
            raise
    return mods


def toc_html(entries) -> str:
    out = ['<ol>']
    for level, hid, title in entries:
        if level == 2:
            out.append(f'<li><a href="#{hid}">{page.html.escape(title)}</a></li>')
        elif level == 3:
            out.append(f'<li class="sub"><a href="#{hid}">{page.html.escape(title)}</a></li>')
        else:
            out.append(f'<li class="sub sub2"><a href="#{hid}">{page.html.escape(title)}</a></li>')
    out.append("</ol>")
    return "".join(out)


def front_html(ctx, info) -> str:
    sub = ctx.text("This report describes the research and the feature work for the Enveda CASMI 2026 competition. "
                   "It is for the owner. It says what exists, how far it was checked and what to do next.", "desc")
    meta = (f'Built {info["date"]} by <code>python -m features.tools.build_report</code> from the files in the repository. '
            f'Generator hash <code>{info["gen_hash"][:12]}</code>.')
    return (f'<header class="front"><h1>{page.html.escape(BRAND)}</h1><p class="lede">{sub}</p>'
            f'<p class="meta">{meta}</p></header>')


def render_pass(R, info, parts):
    checker = ste.STEChecker()
    ctx = nodes.Ctx(R.F, checker)
    htmls = []
    n = 0
    for name, mod in parts:
        n += 1
        sec = mod.build(R, info) if name == "part_repro" else mod.build(R)
        htmls.append(sec.render(ctx, number=n))
    return ctx, htmls, checker


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--research-dir", default=None, help="folder with the earlier research reports (default: search the parent folders)")
    ap.add_argument("--out", default=str(REPO / "docs" / "feature-engineering-report.html"))
    ap.add_argument("--allow-violations", action="store_true", help="write the file even when the style check finds hard violations")
    args = ap.parse_args(argv)
    t0 = time.time()

    inp = sources.Inputs(args.research_dir)
    print(f"repository: {inp.repo}")
    print(f"research folder: {inp.research_dir or 'NOT FOUND (the report will say so)'}")
    missing = [d.rel for d in inp.docs.values() if not d.exists and d.key not in ("build_info", "audit_log", "build_log")
               and not d.key.startswith("main_")]
    if missing and (inp.research_dir is not None or any(not m.startswith(("Research", "external")) for m in missing)):
        print("  missing inputs:", missing)
    data = D.Data(inp)
    facts = sources.Facts()
    R = bundle.Bundle(inp, data, facts)
    date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    info = part_repro.build_info(inp, REPO, date)

    part_core.register(R)
    parts = load_parts()
    for name, mod in parts:
        if hasattr(mod, "register"):
            mod.register(R)

    # pass 1 collects the checker statistics, pass 2 writes them into the standard statement
    ctx, htmls, checker = render_pass(R, info, parts)
    res = checker.run(exclude_where=(part_repro.TITLE,))
    for k, v in (("ste_items", res["n_items"]), ("ste_sentences", res["n_sentences"]), ("ste_words", res["n_words"]),
                 ("ste_mean", res["mean_all"])):
        facts.set(k, v, "style checker of this generator, first render pass")
    ctx, htmls, checker = render_pass(R, info, parts)
    res = checker.run(exclude_where=(part_repro.TITLE,))
    stemod_print = ste.STEChecker.print_summary
    stemod_print(res)

    toc = toc_html(ctx.toc)
    body = front_html(ctx, info) + "".join(htmls)
    doc = page.render_page(TITLE, BRAND, toc, body, DESCRIPTION)
    v = validate.validate(doc)
    print(f"\nHTML structure: {len(doc) / 1e6:.2f} MB, {v['counts'].get('section', 0)} sections, {v['svgs']} SVG drawings, {v['tables']} tables, "
          f"{v['ids']} ids, {v['links']} internal links, {v['external']} external links")
    for pr in v["problems"]:
        print("  PROBLEM:", pr)
    if svg.WARNINGS:
        print("  drawing warnings:")
        for w in svg.WARNINGS[:20]:
            print("   ", w)
    leak = validate.leak_check(doc, REPO)
    if leak is None:
        print("data check: the local sample files are not present, so no check for rows of competition data was made")
    else:
        print("data check for rows of competition data (identifiers must not appear):")
        for ln in leak["info"]:
            print("   ", ln)
        for pr in leak["problems"]:
            print("  PROBLEM: competition data in the page:", pr)
        v["problems"] += [f"competition data: {x}" for x in leak["problems"]]
    bad = bool(res["hard"]) or bool(v["problems"])
    out = Path(args.out)
    if bad and not args.allow_violations:
        print("\nBuild stopped: fix the hard violations above, or use --allow-violations to write the file anyway.")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    print(f"\nwrote {out} ({out.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f} s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

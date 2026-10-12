"""Part 8: sources and licences."""
from __future__ import annotations

import re

from . import charts
from .data import depth_class, depth_label_order
from .mdhtml import plain
from .nodes import C, D, DECISION, Fig, H, LIMIT, MD, NOTE, P, Raw, Section, Table, UL
from .part_families import MDBlock

WORDNUM = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5, "Six": 6, "Seven": 7, "Eight": 8, "Nine": 9, "Ten": 10, "Eleven": 11,
           "Twelve": 12, "Seventeen": 17, "Twenty-six": 26}
TAGS = re.compile(r"(CITATION WRONG|WRONG|IMPRECISE|NOT FOUND|UNVERIFIED|INCOMPATIBLE)")


def register(R):
    g, F = R.grab, R.F
    g("src_total", "loose_md", r"(\d+) sources are in the table; \d+ were opened at their origin", cast=int)
    g("src_opened", "loose_md", r"\d+ sources are in the table; (\d+) were opened at their origin", cast=int)
    for nm, pat in (("src_wrong_cit_w", r"(\w+) citations were wrong"), ("src_attr_w", r"(\w+) attributions were wrong or imprecise"),
                    ("src_abs_w", r"(\w[\w-]*) sources were read as abstracts or bibliographic records only")):
        g(nm, "loose_md", pat)
    F.add("src_wrong_cit", WORDNUM[F["src_wrong_cit_w"]], "features/LOOSE_ENDS.md: summary of sourcing, number word converted")
    F.add("src_attr", WORDNUM[F["src_attr_w"]], "features/LOOSE_ENDS.md: summary of sourcing, number word converted")
    F.add("src_abs", WORDNUM[F["src_abs_w"]], "features/LOOSE_ENDS.md: summary of sourcing, number word converted")
    rows = R.d.sourcing
    F.add("src_rows", len(rows), "features/LOOSE_ENDS.md: rows of the table of sources")
    cls = [depth_class(r["depth"]) for r in rows]
    for lab in depth_label_order():
        key = "src_c_" + re.sub(r"[^a-z]+", "_", lab.lower()).strip("_")
        F.add(key, cls.count(lab), f"features/LOOSE_ENDS.md: table of sources, rows with the depth class '{lab}'")
    nums = set()
    cits = set()
    for r in rows:
        nums |= {int(x) for x in re.findall(r"\[(\d+)\]", r["verdict"])}
        cits |= set(re.findall(r"\((C\d)\)", r["verdict"]))
    F.add("src_attr_found", len(nums), "features/LOOSE_ENDS.md: distinct bracketed numbers in the verdicts")
    F.add("src_cit_found", len(cits), "features/LOOSE_ENDS.md: distinct citation codes in the verdicts")
    nin = [r for r in rows if depth_class(r["depth"]) == "Not opened"]
    F.add("src_not_opened", len(nin), "features/LOOSE_ENDS.md: table of sources, rows that were not opened")
    # NIST ruling in the main checkout copy of competition.md, when present
    g("guard_da", "loose_md", r"F5's (\d\.\d) Da precursor guard", cast=float)
    g("fetch_cut", "loose_md", r"truncates long papers at about ([\d,]+) characters")
    if R.inp.has("main_competition"):
        g("nist_thread", "main_competition", r"\*\*NIST is prohibited:\*\* In \[discussion (\d+)\]")

def build(R) -> Section:
    d, F = R.d, R.F
    rows = d.sourcing
    # figure: depth classes
    items = []
    for lab in depth_label_order():
        key = "src_c_" + re.sub(r"[^a-z]+", "_", lab.lower()).strip("_")
        items.append((lab, F[key], f"{lab}: {F[key]} sources"))
    fig = charts.chart_bars("How deeply each source was read", "Horizontal bars, one per depth class, with the number of sources.", items,
                            "Sources in the table of sources", left=220, minw=560)
    # corrections table
    corr = []
    for r in rows:
        tags = TAGS.findall(r["verdict"])
        if tags:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"])", r["verdict"]) if TAGS.search(s)]
            corr.append([int(plain(str(r["n"]))), MD(r["source"]), D(", ".join(dict.fromkeys(tags))), MD(" ".join(sents))])
    lic_md = re.search(r"### Licence flags for the owner\n(.*?)(?=\n## )", R.inp.text("loose_md"), flags=re.S)
    lic_md = lic_md.group(1).strip() if lic_md else ""
    stab = [[int(plain(str(r["n"]))), MD(r["source"]), MD(r["opened"]), MD(r["read"]), MD(r["depth"]), D(depth_class(r["depth"])), MD(r["licence"]), MD(r["verdict"])]
            for r in rows]
    nist_extra = []
    if R.inp.has("main_competition"):
        nist_extra = [P("The main checkout holds a later copy of the competition reference. In it, a host wrote in thread {nist_thread} that the hosts will disqualify any solution that uses NIST data. "
                        "The ban covers a model trained on NIST data.")]
    kids = [
        P("A feature must not depend on anything that the hosts forbid or that the rules do not allow. The ledger rule says that code needs an OSI licence that allows commercial use. "
          "It says that the hosts forbid NIST-derived data and models. This part shows what the agent read, how deeply and with what result."),
        *nist_extra,
        H(3, "Every source, and how deeply the agent read it", "src-depth"),
        P("The earlier work cited papers and code that it had not opened. One agent then opened the sources at their origin. The table of sources lists {src_rows} sources. "
          "The agent opened {src_opened} of them at their origin. It read {src_abs} sources as an abstract or a bibliographic record only, so no one verified their content."),
        P("The table of this report gives {src_c_abstract_or_record_only} such rows by the depth class below. The agent counted {src_abs}. "
          "The classes come from the free text of the depth column, so the two counts can differ in a few rows."),
        Fig(fig, "The agent read {src_c_abstract_or_record_only} of {src_rows} sources as an abstract or a record only",
            "Horizontal bars with the number of sources in each depth class: full text, code or README, abstract or record only, and not opened.",
            "Data: the table of sources of features/LOOSE_ENDS.md, work of 2026-10-09 and 2026-10-10. Depth classes come from the text of the depth column.",
            id="fig-src-depth"),
        H(3, "Corrections that the check made", "src-corrections"),
        P("The check found {src_attr} wrong or imprecise attributions and {src_wrong_cit} wrong citations. "
          "Each correction is in the ledger fields, the rationales or the code comments. The worst cases follow."),
        UL(["The {guard_da} Da precursor guard is not in the paper that F5 named for it. Its origin is the library `ms_entropy` and a later paper.",
            "Flash entropy search does no binning. The binning in F5 is its own choice.",
            "The tie rule of matchms in greedy matching differs from what F5 said. The F5 report treats the rule as unsettled, because one source page of matchms did not load.",
            "MS2Query has no margin feature. The F5 hit-margin features are the own idea of F5.",
            "The hydrogen-shift range comes from MAGMa and not from MetFrag.",
            "Thread {thread_staff} is a post by Kaggle staff and not by the hosts.",
            "The page of one participant claim does not hold the claim. The claim says that no hidden molecule is in Enveda-180."]),
        Table(["#", "Source", "Verdict label", "Sentences that carry the verdict (source text)"], corr,
              caption="Sources with a wrong, imprecise, unfound or unverified claim. Source: the table of sources of features/LOOSE_ENDS.md."),
        H(3, "Licence flags", "src-licence"),
        P("The check found nothing incompatible in use. Some sources have restrictive licences, and the work uses none of them as code or data. "
          "Two sources trace to NIST-related work. They are constants and a formula, and not data."),
        DECISION("Decide whether the two NIST-related constants are acceptable. The first is the precursor guard of F5, which the library authors took from the settings of NIST software. "
                 "The second is the weighted entropy similarity, whose authors tuned the weights on a benchmark that contained NIST data. "
                 "F3 `cf_` uses a smaller guard for the same purpose, so a replacement is easy. Unweighted variants of the similarity exist in F5 as dropped columns.",
                 title="Decision for the owner: NIST-related constants"),
        MDBlock(lic_md, "Open the licence flags as the loose-ends agent wrote them (source text)"),
        H(3, "The full table of sources", "src-table"),
        P("Use the filter to find a source. The columns are source text, except the depth class, which this report adds."),
        Table(["#", "Source", "Opened at", "Read", "Depth", "Depth class", "Licence", "Verdict on each claim"], stab,
              caption="All sources. Source: the table of sources of features/LOOSE_ENDS.md.", cls="", id="src-full", filter_label="Filter the sources"),
        LIMIT("The agent read web pages through a fetch tool that returns a small model summary of the page. The tool cuts long papers at about {fetch_cut} characters. "
              "So verified means that the agent found the stated passage, and not that it read the whole text. Several papers sit behind a paywall, and the agent read only their abstracts."),
    ]
    return Section("sources", "Sources and licences", kids)

"""Part 14: how to rebuild everything, what this build used, and the writing-standard statement."""
from __future__ import annotations

import hashlib
import html
import platform
import sys
from pathlib import Path

from .nodes import Callout, H, MD, Node, P, Raw, Section, Table, UL

_E = html.escape
TITLE = "Reproducibility and the text standard"


def generator_hash(repo: Path) -> str:
    h = hashlib.sha256()
    files = [repo / "features/tools/build_report.py"] + sorted((repo / "features/tools/report_content").glob("*.py"))
    for f in files:
        if f.is_file():
            h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


class FactsTable(Node):
    """Every number that the text takes from a file, with its origin."""

    def render(self, ctx):
        F = ctx.facts
        rows = []
        for name in sorted(F.values):
            v = F.values[name]
            rows.append(f"<tr><td><code>{_E(name)}</code></td><td class=\"num\">{_E(str(v))}</td><td>{_E(F.origin[name])}</td></tr>")
        return ('<details class="twin"><summary>Open the list of facts ({n})</summary><div class="tablewrap"><table class="hashes">'
                '<thead><tr><th scope="col">Fact</th><th scope="col">Value</th><th scope="col">Where it comes from</th></tr></thead>'
                '<tbody>{rows}</tbody></table></div></details>').format(n=len(rows), rows="".join(rows))


class InputTable(Node):
    def __init__(self, inp):
        self.inp = inp

    def render(self, ctx):
        rows = []
        for d in self.inp.docs.values():
            if d.exists:
                rows.append(f'<tr><td><code>{_E(d.rel)}</code></td><td>found</td><td class="num">{d.size:,}</td>'
                            f'<td class="h">{d.sha256}</td></tr>')
            else:
                rows.append(f'<tr><td><code>{_E(d.rel)}</code></td><td>not found</td><td class="num"></td><td class="h"></td></tr>')
        return ('<div class="tablewrap"><table class="hashes"><caption>Input files of this build</caption><thead><tr>'
                '<th scope="col">File</th><th scope="col">State</th><th scope="col">Bytes</th><th scope="col">SHA-256</th></tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table></div>')


def build(R, info: dict) -> Section:
    inp = R.inp
    cmd = lambda s: Raw(f"<code>{_E(s)}</code>")
    kids = [
        H(3, "Rebuild this report", "repro-rebuild"),
        P("Run one command from the repository root to rebuild this file. The generator reads the files listed below and writes a new file. "
          "It finds the research folder in the parent folders."),
        Raw('<div class="codewrap"><pre><code>python -m features.tools.build_report\n'
            'python -m features.tools.build_report --research-dir PATH --out docs/feature-engineering-report.html</code></pre></div>'),
        P("If the research folder is missing, the report says so and leaves out the earlier research. "
          "If a pattern no longer matches a source document, the build stops and names the file."),
        H(3, "Commands that rebuild the tables", "repro-commands"),
        Table(["Table or file", "Command", "Needs"], [
            ["The ledger file", cmd("python -m features.tools.build_ledger"), "The spec files of the six families"],
            ["The ledger check", cmd("python -m features.tools.build_ledger --check"), "Nothing else"],
            ["The development sample", cmd("python -m features.tools.build_sample"), "train.parquet in the folder data/raw"],
            ["Feature matrix, class-2 regime", cmd("python -m features.tools.build_features --regime class2"), "The sample"],
            ["Feature matrix, class-1 regime", cmd("python -m features.tools.build_features --regime class1_strict"), "The sample"],
            ["The audit file", cmd("python -m features.tools.audit"), "Both feature matrices"],
            ["The tolerance test", cmd("python -m features.tools.audit --compare ppm8"), "A run built with a fragment tolerance of {tol_alt} ppm"],
            ["Precursor calibration", cmd("python -m features.f1_qa.calibrate"), "The sample"],
            ["Carrier set and census", cmd("python -m features.tools.build_carriers"), "train.parquet"],
            ["Detector validation table", cmd("python -m features.f2_qc.validate_carriers"), "The carrier set"],
            ["Detector table by query source", cmd("python -m features.f2_qc.validate_carriers --sample-sources"), "The carrier set and the sample"],
            ["Evidence-map weights", cmd("python -m features.f4_pm.fit_weights"), "The carrier set"],
            ["Family diagnostics", Raw("<code>python -m features.f1_qa.validate</code>, <code>features.f2_qc.validate</code>, "
                                      "<code>features.f3_cs.diagnose_cs</code>, <code>features.f3_cf.diagnose_cf</code>, "
                                      "<code>features.f4_pm.diagnose_f4</code>, <code>features.f5_pl.diagnose_f5</code>"), "The sample"],
            ["The test suite", cmd("python -m pytest experiments features -q"), "RDKit {rdkit_version}"],
        ], caption="Each table in this report comes from a file. This table names the command that remakes the file."),
        H(3, "What this build used", "repro-build"),
        Table(["Item", "Value"], [
            ["Build date (UTC)", Raw(_E(info["date"]))],
            ["Generator", Raw("<code>features/tools/build_report.py</code> and <code>features/tools/report_content/</code>")],
            ["Generator hash (SHA-256)", Raw(f'<code>{info["gen_hash"]}</code>')],
            ["Python", Raw(_E(info["python"]))],
            ["Research folder", Raw(_E(info["research"]))],
            ["Input files found", Raw(_E(info["found"]))],
        ]),
        InputTable(inp),
        H(3, "Where the numbers come from", "repro-facts"),
        P("The text of this report holds no typed number. Each number is a fact. The generator computes a fact from a data file or reads it from a source "
          "document with a pattern. The list below shows every fact, its value and its origin."),
        FactsTable(),
        H(3, "Text standard", "repro-ste"),
        P("The narrative of this report follows the main rules of ASD-STE100 (Simplified Technical English). The generator checks the narrative "
          "with a program before it writes the file. The check stops the build on a hard violation."),
        UL(["The program counts the words of each sentence. The limit is {ste_limit_proc} words in an instruction and {ste_limit_desc} words in a description.",
            "The program counts the sentences of each paragraph. The limit is {ste_limit_par}.",
            "The program rejects contractions, Latin abbreviations, semicolons and the modal verbs that the standard does not approve.",
            "The program rejects a number that someone types into the text. Numbers come from the fact list.",
            "The program lists passive voice patterns, words that end in -ing, words that the standard does not approve and long runs of nouns. The author read the lists and changed the text where possible.",
            "In the last build the program checked {ste_items} text items, {ste_sentences} sentences and {ste_words} words. "
            "The mean length of a sentence was {ste_mean} words."]),
        Callout("limit", ["The text was not checked against the official ASD-STE100 dictionary. A licensed checker has not verified it. "
                          "The author chose the words, and some words can be outside the approved list. "
                          "Treat the text as written in the style of the standard, and not as certified text."],
                title="Not certified"),
        P("The tables of ledger text, the table of sources and the appendices are source text. They are not written to the standard."),
    ]
    return Section("reproducibility", TITLE, kids)


def build_info(inp, repo: Path, date: str) -> dict:
    found = sum(1 for d in inp.docs.values() if d.exists)
    return {
        "date": date,
        "gen_hash": generator_hash(repo),
        "python": f"{platform.python_version()} on {platform.system()}",
        "research": str(inp.research_dir) if inp.research_dir else "not found",
        "found": f"{found} of {len(inp.docs)}",
    }

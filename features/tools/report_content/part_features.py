"""Part 12: every ledger row, with the audit numbers beside it."""
from __future__ import annotations

import html
import math

import pandas as pd

from .data import PREFIX, STATUS_LABEL
from .nodes import Callout, H, Node, P, Raw, Section, UL
from .svg import FAMILY_LABEL, FAMILY_ORDER

_E = html.escape


def _f(x, nd=3):
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return ""
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return ""


FIELDS = [("definition", "Definition"), ("example", "Worked example"), ("rationale", "Rationale"), ("source", "Source"),
          ("inputs", "Inputs"), ("preset", "Peak preset"), ("missing", "Missing-value rule"), ("norm", "Scale"),
          ("needs_rdkit", "Needs RDKit"), ("needs_library", "Reads labelled rows"), ("leakage", "Leakage class"),
          ("notes", "Notes")]


class FeatureTable(Node):
    def __init__(self, led: pd.DataFrame, audit: pd.DataFrame):
        self.led, self.audit = led, audit.set_index("feature")

    def render(self, ctx):
        led, audit = self.led, self.audit
        groups = sorted(led.group.unique())
        opts = lambda vals, labels=None: "".join(
            f'<option value="{_E(v)}">{_E((labels or {}).get(v, v))}</option>' for v in vals)
        fam_labels = {f: FAMILY_LABEL[f] for f in FAMILY_ORDER}
        controls = f"""<div class="controls needs-js" hidden>
<label>Search all text<input type="search" id="f-q" autocomplete="off" placeholder="name, word, number"></label>
<label>Family<select id="f-family"><option value="">all</option>{opts(FAMILY_ORDER, fam_labels)}</select></label>
<label>Level<select id="f-level"><option value="">all</option>{opts(["molecule", "candidate", "pair"])}</select></label>
<label>Status<select id="f-status"><option value="">all</option>{opts(["verified_local", "interface", "dropped"], {"verified_local": "ranker feature", "interface": "interface column", "dropped": "dropped"})}</select></label>
<label>Group<select id="f-group"><option value="">all</option>{opts(groups)}</select></label>
<label>Cost<select id="f-cost"><option value="">all</option>{opts(["low", "med"])}</select></label>
<label>Reads labelled rows<select id="f-lib"><option value="">all</option><option value="yes">yes</option><option value="no">no</option></select></label>
<label>Prior flag<select id="f-prior"><option value="">all</option><option value="yes">prior</option><option value="no">not a prior</option></select></label>
<button type="button" class="btn" id="f-reset">Reset</button>
<button type="button" class="btn" data-expand="#ftable details.fdetail" data-open="1">Open all details</button>
<button type="button" class="btn" data-expand="#ftable details.fdetail" data-open="0">Close all details</button>
</div>
<p class="count-line needs-js" id="f-count" hidden></p>"""
        head_cols = [("Feature", "sName", 0), ("Family", "sFam", 0), ("Group", "sGroup", 0), ("Level", "sLevel", 0),
                     ("Status", "sStatus", 0), ("Cost", "sCost", 0), ("Labels", "sLib", 0), ("Coverage", "sCov", 1),
                     ("AUC class 2", "sAuc2", 1), ("AUC class 1", "sAuc1", 1)]
        th = "".join(f'<th scope="col"><button type="button" data-sort="{k}" data-num="{n}" title="Sort by this column">{_E(t)}</button></th>'
                     for t, k, n in head_cols)
        # JavaScript off: the sort buttons do nothing, the table is complete.
        rows = []
        for r in led.itertuples(index=False):
            a = audit.loc[r.name] if r.name in audit.index else None
            fam = r.family
            pref = PREFIX[fam]
            lib = "yes" if r.needs_library else "no"
            auc2 = a.auc_isomer_c2 if a is not None else float("nan")
            auc1 = a.auc_isomer_c1s if a is not None else float("nan")
            cov = a.coverage if a is not None else float("nan")

            def auc_cell(v):
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    return '<td class="num dim">-</td>'
                cls = "num sig" if abs(v - 0.5) >= 0.10 else "num"
                return f'<td class="{cls}">{v:.3f}</td>'

            main = (
                f'<tr class="main"><td class="nm">{_E(r.name)}</td>'
                f'<td><span class="fam fam-{pref}"><i></i>{_E(FAMILY_LABEL[fam])}</span></td>'
                f'<td>{_E(r.group)}</td><td>{_E(r.level)}</td>'
                f'<td><span class="pill {STATUS_LABEL[r.status]}">{STATUS_LABEL[r.status]}</span></td>'
                f'<td>{_E(r.cost)}</td>'
                f'<td>{"labels (oof)" if r.needs_library else "none"}{", prior" if r.prior else ""}</td>'
                f'<td class="num">{"" if math.isnan(cov) else f"{cov * 100:.1f}%"}</td>'
                f'{auc_cell(auc2)}{auc_cell(auc1)}</tr>')
            dl = []
            for key, label in FIELDS:
                v = getattr(r, key)
                if v is None or str(v).strip() == "" or (key in ("needs_rdkit", "needs_library") and False):
                    continue
                dl.append(f"<dt>{_E(label)}</dt><dd>{_E(str(v))}</dd>")
            if r.prior:
                dl.append("<dt>Prior flag</dt><dd>yes: a popularity-like feature that the owner should ablate with the other priors</dd>")
            if a is not None:
                dl.append("<dt>Audit, class 2</dt><dd>" + _audit_line(a, "c2") + "</dd>")
                dl.append("<dt>Audit, class 1</dt><dd>" + _audit_line(a, "c1s") + "</dd>")
                dl.append(f"<dt>Audit, both</dt><dd>unique values {int(a.n_unique)}, share of zeros {_f(a.frac_zero)}</dd>")
            snippet = str(r.definition)
            snippet = snippet if len(snippet) <= 120 else snippet[:117].rstrip() + "..."
            det = (f'<tr class="det"><td colspan="10"><details class="fdetail"><summary>{_E(snippet)}</summary>'
                   f'<dl>{"".join(dl)}</dl></details></td></tr>')
            data = (f'data-family="{fam}" data-level="{r.level}" data-status="{r.status}" data-group="{_E(r.group)}" '
                    f'data-cost="{r.cost}" data-lib="{lib}" data-prior="{"yes" if r.prior else "no"}" '
                    f'data-s-name="{_E(r.name)}" data-s-fam="{fam}" data-s-group="{_E(r.group)}" data-s-level="{r.level}" '
                    f'data-s-status="{r.status}" data-s-cost="{r.cost}" data-s-lib="{lib}" '
                    f'data-s-cov="{_f(cov, 4)}" data-s-auc2="{_f(auc2, 4)}" data-s-auc1="{_f(auc1, 4)}"')
            rows.append(f'<tbody class="feat" {data}>{main}{det}</tbody>')
        table = (f'<div class="ftable-wrap"><table class="ft" id="ftable"><caption class="sr">Ledger rows</caption>'
                 f'<thead><tr>{th}</tr></thead>{"".join(rows)}</table></div>')
        return controls + table


def _audit_line(a, reg: str) -> str:
    cov = a[f"coverage_{reg}"]
    ai, aa, n = a[f"auc_isomer_{reg}"], a[f"auc_all_{reg}"], a[f"n_isomer_mol_{reg}"]
    s = f"coverage {cov * 100:.1f}%"
    if isinstance(ai, float) and not math.isnan(ai):
        s += f"; AUC against same-formula decoys {ai:.3f} (on {int(n)} molecules); AUC against all decoys {aa:.3f}"
    else:
        s += "; no AUC (molecule-level or candidate-level feature, or no value for the truth in this regime)"
    return s


def build(R) -> Section:
    d = R.d
    n = len(d.led)
    kids = [
        P("This table lists every row of the ledger. The count is {n_ledger}: {n_ranker} ranker features, {n_interface} interface columns "
          "and {n_dropped} dropped rows. No row is cut."),
        P("Each row shows the audit numbers beside the ledger fields. Coverage is the share of rows that have a value. "
          "The AUC columns hold the within-molecule AUC against same-formula decoys in the two regimes. "
          "Class 2 means that the library has no spectrum of the true structure. Class 1 means that the library lacks only the spectra from the source of the molecule."),
        P("An AUC below {auc_half} means that a lower value is better. An AUC of {auc_half} means no signal on the sample. "
          "A bold AUC differs from {auc_half} by at least {auc_sig:.2f}. A dash means that the audit has no AUC for the row. "
          "Molecule-level and candidate-level features have no AUC, and dropped and interface rows are not audited."),
        Callout("note", ["Use the filters to find rows. Click a column name to sort. Click a definition to open the full ledger text. "
                         "The ledger text is source text. The agents wrote it, and it does not follow the standard."],
                title="How to use the table"),
        Raw('<noscript><div class="callout note"><span class="tag">JavaScript is off</span>'
            "<p>The filters and the sort buttons need JavaScript. All rows are still in the page. Use the search function of the browser.</p></div></noscript>"),
        FeatureTable(d.led, d.audit),
    ]
    return Section("features", "The features themselves", kids)

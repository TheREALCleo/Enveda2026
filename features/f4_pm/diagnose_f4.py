"""Run F4 on the local sample with the real F1 / F2 / F3 outputs and write diagnostics.

    python -m features.f4_pm.diagnose_f4            # reuse the cached F3 table if present
    python -m features.f4_pm.diagnose_f4 --fresh    # recompute F3's cs_ table (about 1 min)
    python -m features.f4_pm.diagnose_f4 --notes    # also rewrite the measured sentence of every live note
                                                    # in status.py from the fresh diag.csv

Writes data/fe_sample/cache_f4/{pm_sample.parquet, diag.csv, redundancy.csv}.
Besides the shared `basic_stats`, `pair_report` and `redundancy`, three
columns are added because the shared `auc_all` mixes two questions:

  auc_formula   truth against decoys with a DIFFERENT formula only (what the
                formula-level features are for; isomers tie and pull auc_all
                towards 0.5 in proportion to their share of the pool).
  n_var         molecules in which the feature takes at least two values over
                the truth and its same-formula decoys.
  auc_var_iso   auc_isomer restricted to those molecules (a sparse detector is
                0.5 wherever it is silent, which hides whether it works where
                it speaks).

Sample diagnostics are not MRR@25.
"""
from __future__ import annotations

import importlib
import json
import re
import sys
import time

import numpy as np
import pandas as pd

from features.common import sample
from features.common.paths import SAMPLE_DIR
from features.tools import diagnose
from features.f4_pm import compute as C

CACHE = SAMPLE_DIR / "cache_f4"


def _other(mod, *args):
    try:
        t = time.time()
        out = importlib.import_module(mod).compute(*args)
        print(f"{mod}: {out.shape} in {time.time() - t:.1f}s")
        return out
    except Exception as exc:  # another family may not be importable yet
        print(f"{mod} unavailable: {type(exc).__name__}: {str(exc)[:160]}")
        return None


def real_inputs(fresh: bool = False):
    q = sample.load_queries()
    cands = sample.load_candidates()
    qa = _other("features.f1_qa.compute", q)
    qc = _other("features.f2_qc.compute", q)
    path = CACHE / "cs_real.parquet"
    if path.exists() and not fresh:
        cs = pd.read_parquet(path)
    else:
        cs = _other("features.f3_cs.compute", cands.drop_duplicates("cand_key")[["cand_key", "smiles"]])
        if cs is not None:
            CACHE.mkdir(exist_ok=True)
            cs.to_parquet(path)
    return q, cands, qa, qc, cs


def extra_report(table: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    meta = candidates.drop_duplicates(["molecule_id", "cand_key"]).set_index(["molecule_id", "cand_key"])
    joined = table.join(meta[["is_true", "same_formula"]], how="inner")
    groups = [(g.is_true.to_numpy(), g.same_formula.to_numpy(), g[table.columns].to_numpy(dtype="float64"))
              for _, g in joined.groupby(level="molecule_id", sort=False)]
    rows = []
    for j, col in enumerate(table.columns):
        af, av, nv = [], [], 0
        for is_true, same, mat in groups:
            x = mat[:, j]
            ok = np.isfinite(x)
            t = is_true & ok
            if not t.any():
                continue
            d_other = ok & ~is_true & ~same
            d_iso = ok & ~is_true & same
            if d_other.any():
                af.append(diagnose._auc(x[t], x[d_other]))
            if d_iso.any() and len(np.unique(x[t | d_iso])) > 1:
                nv += 1
                av.append(diagnose._auc(x[t], x[d_iso]))
        rows.append(dict(feature=col, auc_formula=float(np.mean(af)) if af else np.nan,
                         n_formula_molecules=len(af), n_var=nv,
                         auc_var_iso=float(np.mean(av)) if av else np.nan))
    return pd.DataFrame(rows).set_index("feature")


_FORMULA_NOTE = re.compile(r"^Sample, real F1/F2/F3 inputs: coverage [\d.]+(?:, non-zero in \d+% of pairs)?; "
                           r"auc_formula [\d.]+ over \d+ molecules \(auc_all [\d.]+\); identical for isomers\.")
_PAIR_NOTE = re.compile(r"^Sample, real F1/F2/F3 inputs: coverage [\d.]+(?:, non-zero in \d+% of pairs)?; auc_all [\d.]+, "
                        r"auc_formula [\d.]+, auc_isomer [\d.]+; varies among truth and isomer decoys in \d+ molecules, "
                        r"auc there [\d.]+\.?")


def measured_sentence(r, formula_level: bool) -> str:
    """The generated first sentence of a status.py note, from one row of diag.csv."""
    head = f"Sample, real F1/F2/F3 inputs: coverage {r.coverage:.2f}"
    if r.frac_zero >= 0.5:
        head += f", non-zero in {round(100 * r.coverage * (1 - r.frac_zero))}% of pairs"
    if formula_level:
        return (head + f"; auc_formula {r.auc_formula:.3f} over {int(r.n_formula_molecules)} molecules "
                f"(auc_all {r.auc_all:.3f}); identical for isomers.")
    return (head + f"; auc_all {r.auc_all:.3f}, auc_formula {r.auc_formula:.3f}, auc_isomer {r.auc_isomer:.3f}; "
            f"varies among truth and isomer decoys in {int(r.n_var)} molecules, auc there {r.auc_var_iso:.3f}.")


def refresh_notes(rep: pd.DataFrame) -> int:
    """Rewrite the measured sentence of each verified_local note in status.py; hand-written tails stay."""
    from pathlib import Path
    from features.f4_pm.status import STATUS
    path = Path(__file__).resolve().parent / "status.py"
    text = path.read_text(encoding="utf-8")
    n = 0
    for name, (status, note) in STATUS.items():
        if status != "verified_local" or name not in rep.index:
            continue
        m_f, m_p = _FORMULA_NOTE.match(note), _PAIR_NOTE.match(note)
        m = m_f or m_p
        if not m:
            continue
        new = measured_sentence(rep.loc[name], bool(m_f)) + note[m.end():]
        if new != note:
            old_lit, new_lit = json.dumps(note, ensure_ascii=False), json.dumps(new, ensure_ascii=False)
            assert text.count(old_lit) == 1, name
            text = text.replace(old_lit, new_lit)
            n += 1
    path.write_text(text, encoding="utf-8")
    return n


def main(argv):
    q, cands, qa, qc, cs = real_inputs("--fresh" in argv)
    pairs = cands[["molecule_id", "cand_key", "smiles"]]
    t = time.time()
    table = C.compute(q, pairs, qc=qc, cs=cs, qa=qa, include_dropped="--all" in argv)
    dt = time.time() - t
    units = int(cands.groupby("molecule_id").formula.nunique().sum())
    print(f"F4: {table.shape} in {dt:.1f}s = {1000 * dt / len(pairs):.2f} ms per pair, "
          f"{1000 * dt / units:.1f} ms per (molecule, formula); {units} such units")
    CACHE.mkdir(exist_ok=True)
    table.to_parquet(CACHE / "pm_sample.parquet")
    rep = diagnose.basic_stats(table).join(diagnose.pair_report(table, cands)).join(extra_report(table, cands))
    labels = sample.load_labels()
    mol = table.groupby(level="molecule_id").mean()
    rep["ks_np_vs_e180"] = diagnose.source_shift(mol, labels)
    rep.to_csv(CACHE / "diag.csv")
    red = diagnose.redundancy(table)
    red.to_csv(CACHE / "redundancy.csv", index=False)
    if "--notes" in argv and "--all" not in argv:
        print(f"status.py: measured sentence refreshed for {refresh_notes(rep)} features")
    cols = ["coverage", "n_unique", "frac_zero", "auc_all", "auc_formula", "auc_isomer", "n_var", "auc_var_iso", "top1"]
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        print(rep[cols].round(3).to_string())
        print(red.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

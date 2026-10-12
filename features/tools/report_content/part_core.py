"""Facts that many parts of the report use, computed from the ledger, the audit file and the charter."""
from __future__ import annotations

import re

import numpy as np

from .data import FAMS, PREFIX
from .ste import LIMITS, MAX_SENTENCES


def register(R):
    d, F = R.d, R.F
    led = d.led
    src = "features/LEDGER.csv"
    R.fact("n_ledger", len(led), f"{src}: number of rows")
    for st, name in (("verified_local", "ranker"), ("interface", "interface"), ("dropped", "dropped")):
        R.fact(f"n_{name}", int((led.status == st).sum()), f"{src}: rows with status {st}")
    rk = d.ranker
    for lv, name in (("molecule", "mol"), ("candidate", "cand"), ("pair", "pair")):
        R.fact(f"n_{name}", int((rk.level == lv).sum()), f"{src}: ranker rows at level {lv}")
    for fam in FAMS:
        p = PREFIX[fam]
        for st, name in (("verified_local", "ranker"), ("interface", "interface"), ("dropped", "dropped")):
            R.fact(f"n_{p}_{name}", d.count(fam, st), f"{src}: family {fam}, status {st}")
        R.fact(f"n_{p}_all", d.count(fam), f"{src}: family {fam}")
    R.fact("n_prior_ranker", int(rk.prior.sum()), f"{src}: ranker rows with prior True")
    R.fact("n_prior_rows", int(led.prior.sum()), f"{src}: all rows with prior True")
    R.fact("n_oof_ranker", int(rk.needs_library.sum()), f"{src}: ranker rows that read labelled rows (needs_library True)")
    R.fact("n_groups", int(led.group.nunique()), f"{src}: number of different groups")
    R.fact("n_cost_med", int((rk.cost == "med").sum()), f"{src}: ranker rows with cost med")
    R.fact("n_rdkit_ranker", int((rk.needs_rdkit == "True").sum()), f"{src}: ranker rows that need RDKit")
    R.fact("n_levels", int(led.level.nunique()), f"{src}: number of levels")
    R.fact("n_families", int(led.family.nunique()), f"{src}: number of families")

    # constants quoted from the documents
    R.fact("auc_half", 0.5, "definition of the AUC: 0.5 means no separation (features/tools/diagnose.py)")
    sig = R.grab("auc_sig", "ledger_md", r"by (0\.\d+) AUC or more", cast=float)
    tol = R.grab("auc_silent_tol", "ledger_md", r"within (0\.\d+) of 0\.5 against same-formula", cast=float)
    R.grab("rdkit_version", "agents", r"RDKit (\d{4}\.\d{2}\.\d)")
    R.grab("max_guesses", "competition", r"up to (\d+) candidate SMILES", cast=int)
    R.grab("test_molecules", "data", r"\*\*(\d+) molecules\*\*", cast=int)
    R.grab("test_spectra", "data", r"Approximately \*\*([\d,]+) spectra\*\* representing", cast=int)
    R.grab("spectra_min", "data", r"\*\*(\d+)[–-]\d+ spectra per molecule\*\*", cast=int)
    R.grab("spectra_max", "data", r"\*\*\d+[–-](\d+) spectra per molecule\*\*", cast=int)
    R.grab("spectra_median", "data", r"median \*\*(\d+)\*\*", cast=int)

    # audit counts
    a = d.audit
    pair = d.audit_pairs()
    R.fact("n_audited", len(a), "features/AUDIT.csv: rows")
    R.fact("n_pair_audited", len(pair), "features/AUDIT.csv: rows at pair level")
    s2 = (pair.auc_isomer_c2 - 0.5).abs()
    s1 = (pair.auc_isomer_c1s - 0.5).abs()
    eps = 1e-9
    R.fact("n_c2_sig", int((s2 >= sig - eps).sum()), "features/AUDIT.csv: pair features with |auc_isomer_c2 - 0.5| at least the threshold")
    R.fact("n_c1s_sig", int((s1 >= sig - eps).sum()), "features/AUDIT.csv: pair features with |auc_isomer_c1s - 0.5| at least the threshold")
    R.fact("n_c2_noauc", int(s2.isna().sum()), "features/AUDIT.csv: pair features without auc_isomer_c2")
    R.fact("n_c1s_noauc", int(s1.isna().sum()), "features/AUDIT.csv: pair features without auc_isomer_c1s")
    silent_c1 = s1 <= tol + eps
    silent_c2 = s2 <= tol + eps
    R.fact("n_silent", int((silent_c1 & (silent_c2 | s2.isna())).sum()),
           "features/AUDIT.csv: pair features within the tolerance of 0.5 in class 1 and, where class 2 has a value, in class 2")
    R.fact("n_silent_strict", int((silent_c1 & silent_c2).sum()),
           "features/AUDIT.csv: pair features within the tolerance of 0.5 in both regimes, both defined")
    cov_low = R.grab("cov_low_pct", "ledger_md", r"have a value for under (\d+)% of rows", cast=int)
    cov_thin = R.fact("cov_thin_pct", 5, "features/tools/audit.py: thin means a coverage under 0.05")
    R.fact("n_cov_low", int((a.coverage < cov_low / 100).sum()), "features/AUDIT.csv: ranker features with coverage under the low threshold")
    R.fact("n_cov_thin", int((a.coverage < cov_thin / 100).sum()), "features/AUDIT.csv: ranker features with coverage under the thin threshold")
    R.fact("n_const", int((a.n_unique <= 1).sum()), "features/AUDIT.csv: ranker features with one unique value or fewer")
    R.fact("n_unique_min", int(a.n_unique.min()), "features/AUDIT.csv: smallest number of unique values")
    # numbers the charter states, kept to compare with the audit file
    for nm, pat in (("charter_c2_sig", r"Of the \d+ pair features, (\d+) separate"),
                    ("charter_c1s_sig", r"and (\d+) do with only the query's own source hidden"),
                    ("charter_noauc", r"Another (\d+) exist only when"),
                    ("charter_silent", r"(\d+) pair features sit within 0\.02 of 0\.5"),
                    ("charter_cov_low", r"(\w+) have a value for under 20% of rows")):
        v = R.inp.grab("ledger_md", pat)
        R.fact(nm, int(v) if v.isdigit() else {"Eleven": 11}.get(v, v), "features/LEDGER.md: audit statement")

    # placeholders for the style statistics, replaced between the two render passes
    for k, v in (("ste_items", 0), ("ste_sentences", 0), ("ste_words", 0), ("ste_mean", 0.0)):
        if k not in F:
            R.fact(k, v, "style checker of this generator")
    R.fact("ste_limit_proc", LIMITS["proc"], "ASD-STE100 sentence limit for instructions, as set in ste.py")
    R.fact("ste_limit_desc", LIMITS["desc"], "ASD-STE100 sentence limit for descriptions, as set in ste.py")
    R.fact("ste_limit_par", MAX_SENTENCES, "ASD-STE100 limit of sentences in a paragraph, as set in ste.py")

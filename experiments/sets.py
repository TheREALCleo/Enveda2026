"""Feature sets for the ablations, all derived from features/LEDGER.csv (ranker rows only).

    all                       the 426 ranker features
    family:<f>                f1_qa, f2_qc, f3_cs, f3_cf, f4_pm, f5_pl
    group:<f>.<group>         the ledger's 44 groups inside families
    x:priors                  the seven popularity priors (ledger item 11), from the `prior` column
    x:needs_library           everything that reads labelled training rows (`needs_library`), 106 columns
    x:label_free              the complement
    x:formula_level           candidate and pair features that are identical for isomers by construction:
                              cs_f_*, cs_prior_formula_logn, every pm_ feature whose ledger inputs name no
                              structure column (no cs_ column other than the cs_f_ formula counts: mass,
                              isotope, formula-level explanation, pool, four formula-only evidence columns;
                              the 43 that features/f4_pm/REPORT.md lists), and pl_ana_dform_*
    x:structure_level         the other candidate and pair features: these are what can rank isomers
    x:interface_agreement     pm_ features that set a molecule-level detector (qc_, qa_) against a
                              candidate-level structure count (cs_): 38 of the evidence and adduct columns
    x:level_molecule / _candidate / _pair
    x:cost_med                features the ledger marks `med` (none is `high`)

`python -m experiments ablate --list-sets` prints every set with its size.
"""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from experiments.config import REPO_ROOT

LEDGER = REPO_ROOT / "features" / "LEDGER.csv"
NOT_RANKER = ("interface", "dropped")
FAMILIES = ("f1_qa", "f2_qc", "f3_cs", "f3_cf", "f4_pm", "f5_pl")
PRIORS_EXPECTED = {"cs_prior_formula_logn", "cs_prior_max_tanimoto", "cs_prior_ringsys_logn", "cs_prior_scaffold_logn",
                   "pm_pool_formula_share", "pl_ref_n_spectra", "pl_ref_n_sources"}


@lru_cache(maxsize=1)
def ledger() -> pd.DataFrame:
    df = pd.read_csv(LEDGER)
    df = df[~df.status.isin(NOT_RANKER)].reset_index(drop=True)
    for col in ("needs_library", "prior"):
        df[col] = df[col].astype(str).str.lower().eq("true")
    df["inputs"] = df["inputs"].fillna("")
    return df


@lru_cache(maxsize=1)
def all_sets() -> dict:
    """Set name -> feature names, in ledger order."""
    led = ledger()
    sets = {"all": led.name.tolist()}
    for fam in FAMILIES:
        sets[f"family:{fam}"] = led.name[led.family == fam].tolist()
    for (fam, group), part in led.groupby(["family", "group"], sort=True):
        sets[f"group:{fam}.{group}"] = part.name.tolist()
    # a candidate-side input other than the formula counts (cs_f_*) means the feature reads the structure
    reads_cs = led.inputs.map(lambda s: any(t.startswith("cs_") and not t.startswith("cs_f_") for t in str(s).split("|")))
    pm = led.family == "f4_pm"
    formula = ((led.family == "f3_cs") & (led.group == "formula")) | (led.name == "cs_prior_formula_logn") \
        | (pm & ~reads_cs) | led.name.str.startswith("pl_ana_dform_")
    within = led.level.isin(["candidate", "pair"])
    sets["x:priors"] = led.name[led.prior].tolist()
    sets["x:needs_library"] = led.name[led.needs_library].tolist()
    sets["x:label_free"] = led.name[~led.needs_library].tolist()
    sets["x:formula_level"] = led.name[formula].tolist()
    sets["x:structure_level"] = led.name[within & ~formula].tolist()
    sets["x:interface_agreement"] = led.name[pm & reads_cs].tolist()
    for level in ("molecule", "candidate", "pair"):
        sets[f"x:level_{level}"] = led.name[led.level == level].tolist()
    sets["x:cost_med"] = led.name[led.cost == "med"].tolist()
    return sets


def names_of_kind(kind: str) -> list:
    sets = all_sets()
    if kind == "families":
        return [n for n in sets if n.startswith("family:")]
    if kind == "groups":
        return [n for n in sets if n.startswith("group:")]
    if kind == "cross":
        return [n for n in sets if n.startswith("x:")]
    if kind == "all":
        return [n for n in sets if n != "all"]
    if kind in sets:
        return [kind]
    raise KeyError(f"unknown feature set or kind: {kind!r} (see `python -m experiments ablate --list-sets`)")


def select(kinds) -> list:
    """Ordered, de-duplicated set names for a list of kinds and/or set names."""
    out: list = []
    for kind in ([kinds] if isinstance(kinds, str) else kinds):
        for name in names_of_kind(kind):
            if name not in out:
                out.append(name)
    return out


def features_of(spec) -> list:
    """Features of a set name, or the union of several ('a' or ['a', 'b']), in ledger order."""
    sets = all_sets()
    names = [spec] if isinstance(spec, str) else list(spec)
    wanted = set()
    for n in names:
        if n not in sets:
            raise KeyError(f"unknown feature set {n!r}")
        wanted |= set(sets[n])
    return [f for f in sets["all"] if f in wanted]


def cumulative_steps() -> list:
    """Disjoint steps covering all ranker features, ordered by what they cost to compute (cheap first).

    Costs are the families' measured sample costs (features/LEDGER.md, state table): molecule-level
    features cost milliseconds per molecule, formula-level pair features scale with distinct formulas,
    structure-level ones with candidates, the library families with library size, and the nearest-
    neighbour prior is the most expensive column of all (about 30 ms per candidate).
    """
    s = all_sets()
    pm_form = [f for f in s["family:f4_pm"] if f in set(s["x:formula_level"])]
    base = [f for f in pm_form if f.startswith(("pm_mass_", "pm_iso_"))]
    pl_cheap = s["group:f5_pl.ref"] + s["group:f5_pl.own"] + s["group:f5_pl.hit"]
    steps = [
        ("1 mass and isotope (formula-level)", base),
        ("2 + F1 acquisition (molecule)", s["family:f1_qa"]),
        ("3 + F2 fragment chemistry (molecule)", s["family:f2_qc"]),
        ("4 + formula-level explanation and pool", [f for f in pm_form if f not in set(base)]),
        ("5 + F3 candidate descriptors, no priors", [f for f in s["family:f3_cs"] if f not in set(s["group:f3_cs.prior"])]),
        ("6 + F4 evidence and adduct agreement", s["x:interface_agreement"]),
        ("7 + F3 in-silico fragmentation", s["family:f3_cf"]),
        ("8 + F5 reference, own-spectra and hit features", pl_cheap),
        ("9 + F5 analog and count-table features", s["group:f5_pl.ana"] + s["group:f5_pl.te"]),
        ("10 + F3 priors (nearest neighbour search)", s["group:f3_cs.prior"]),
    ]
    seen: set = set()
    out = []
    for label, feats in steps:
        feats = [f for f in feats if f not in seen]
        seen |= set(feats)
        out.append((label, feats))
    missing = [f for f in s["all"] if f not in seen]
    if missing:
        raise RuntimeError(f"cumulative steps miss {len(missing)} ranker features, e.g. {missing[:5]}")
    return out


def level_of() -> dict:
    return dict(zip(ledger().name, ledger().level))


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()

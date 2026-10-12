"""The official metric: structure key, MRR@25 arithmetic, and a scorer that mirrors the metric notebook.

The key is the one in competition.md ("Official metric implementation", notebook version 14):

    mol = Chem.MolFromSmiles(smiles); Chem.RemoveStereochemistry(mol)
    canonical = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    key = Chem.MolToInchiKey(canonical)[:14]

`describe` computes that key together with by-products the harness needs (the canonical tautomer as
SMILES, formula, mass, Murcko scaffold); `python -m experiments keys` checks it against
features.common.paths.metric_key on a random sample of real structures, and the tests check the
documented glucose example. Needs RDKit 2026.03.3: tautomer output changes between releases.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from features.common import chem

K = 25
_ENUM = None
INFO_COLUMNS = ["smiles", "metric_key", "canon_smiles", "formula", "mono_mass", "charge", "heavy_atoms",
                "has_isotope", "scaffold"]


def metric_key(smiles):
    """Official key via features.common.paths.metric_key; None when it cannot be computed."""
    from features.common.paths import metric_key as official
    key = official(smiles) if isinstance(smiles, str) and smiles else None
    return key or None


def hill(comp: dict) -> str:
    """Hill-order formula string without a charge mark: C, H, then the other elements alphabetically."""
    order = [e for e in ("C", "H") if e in comp] if "C" in comp else []
    order += sorted(e for e in comp if e not in order)
    return "".join(f"{e}{comp[e] if comp[e] != 1 else ''}" for e in order if comp[e] > 0)


def describe(smiles) -> dict:
    """Key and by-products for one SMILES. Every field but `smiles` is None/NaN when the key fails."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.Scaffolds import MurckoScaffold
    global _ENUM
    out = dict(smiles=smiles, metric_key=None, canon_smiles=None, formula=None, mono_mass=math.nan, charge=0,
               heavy_atoms=0, has_isotope=False, scaffold=None)
    if not isinstance(smiles, str) or not smiles:
        return out
    if _ENUM is None:
        RDLogger.DisableLog("rdApp.*")
        _ENUM = rdMolStandardize.TautomerEnumerator()
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return out
        Chem.RemoveStereochemistry(mol)
        canonical = _ENUM.Canonicalize(mol)
        key = Chem.MolToInchiKey(canonical)[:14]
    except Exception:
        return out
    if not key:
        return out
    out["metric_key"] = key
    try:
        out["canon_smiles"] = Chem.MolToSmiles(canonical)
        comp, charge, isotope = {}, 0, False
        for atom in canonical.GetAtoms():
            sym = atom.GetSymbol()
            comp[sym] = comp.get(sym, 0) + 1
            nh = atom.GetTotalNumHs()
            if nh:
                comp["H"] = comp.get("H", 0) + nh
            charge += atom.GetFormalCharge()
            isotope |= atom.GetIsotope() != 0
        out["formula"], out["charge"], out["has_isotope"] = hill(comp), int(charge), bool(isotope)
        out["heavy_atoms"] = int(canonical.GetNumHeavyAtoms())
        if all(el in chem.MONO for el in comp):
            out["mono_mass"] = float(chem.composition_mass(comp))
        else:
            from rdkit.Chem import Descriptors
            out["mono_mass"] = float(Descriptors.ExactMolWt(canonical))
        try:
            out["scaffold"] = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(canonical))
        except Exception:
            out["scaffold"] = ""
    except Exception:
        pass
    return out


def describe_many(smiles_list) -> pd.DataFrame:
    return pd.DataFrame([describe(s) for s in smiles_list], columns=INFO_COLUMNS)


# ----------------------------------------------------------------------------- MRR arithmetic
def _harmonic(k: int, upto: int) -> np.ndarray:
    """H[r] = sum of 1/i for i = 1..min(r, k); H[0] = 0."""
    terms = np.zeros(upto + 1)
    top = min(k, upto)
    terms[1:top + 1] = 1.0 / np.arange(1, top + 1)
    return np.cumsum(terms)


def reciprocal_rank(n_above: int, n_tied: int = 0, k: int = K) -> float:
    """Expected reciprocal rank at k of a truth with n_above decoys strictly ahead and n_tied tied with it.

    Ties are broken uniformly at random, which is what an arbitrary sort does on average: the truth
    is equally likely at each of ranks n_above + 1 .. n_above + n_tied + 1. A rank past k scores 0.
    """
    h = _harmonic(k, n_above + n_tied + 1)
    return float((h[n_above + n_tied + 1] - h[n_above]) / (n_tied + 1))


def group_rr(group, score, is_true, weight=None, k: int = K) -> pd.DataFrame:
    """Per group (one molecule's candidate list): reciprocal rank at k of its single true candidate.

    group, score, is_true are aligned arrays over candidate rows, in any order. A NaN score ranks last.
    A group without a true row scores 0 (the truth was not retrieved); two true rows in one group is
    an error, because pools are deduplicated by the metric key. With `weight` (candidates per sampled
    candidate, 1.0 for unsampled ones) `rr_window` extrapolates the rank to the whole mass window:
    rank = 1 + sum of weights of the decoys ahead (half weight for tied ones). It is an estimate.
    """
    codes, uniques = pd.factorize(np.asarray(group), sort=False)
    g = len(uniques)
    sc = np.asarray(score, dtype=np.float64)
    sc = np.where(np.isnan(sc), -np.inf, sc)
    t = np.asarray(is_true, dtype=bool)
    n_true = np.bincount(codes, t, g).astype(np.int64)
    if (n_true > 1).any():
        bad = uniques[np.flatnonzero(n_true > 1)[:5]].tolist()
        raise ValueError(f"more than one true candidate in a group: {bad}")
    s_true = np.full(g, np.inf)
    s_true[codes[t]] = sc[t]
    st = s_true[codes]
    above = ~t & (sc > st)
    tied = ~t & (sc == st)
    n_above = np.bincount(codes, above, g).astype(np.int64)
    n_tied = np.bincount(codes, tied, g).astype(np.int64)
    n_cand = np.bincount(codes, minlength=g).astype(np.int64)
    h = _harmonic(k, int(n_cand.max()) + 1 if g else 1)
    has = n_true == 1
    rr = np.where(has, (h[np.minimum(n_above + n_tied + 1, len(h) - 1)] - h[np.minimum(n_above, len(h) - 1)])
                  / (n_tied + 1), 0.0)
    out = pd.DataFrame({"rr": rr, "n_above": n_above, "n_tied": n_tied, "n_cand": n_cand, "has_truth": has},
                       index=pd.Index(uniques, name="group"))
    if weight is not None:
        w = np.asarray(weight, dtype=np.float64)
        rank_w = 1.0 + np.bincount(codes, above * w, g) + 0.5 * np.bincount(codes, tied * w, g)
        out["rank_window"] = np.where(has, rank_w, np.nan)
        out["rr_window"] = np.where(has & (rank_w <= k), 1.0 / rank_w, 0.0)
    return out


def top_k(group, cand, score, k: int = K) -> pd.DataFrame:
    """The k best distinct candidates per group, best first (ties keep input order)."""
    df = pd.DataFrame({"group": np.asarray(group), "cand": np.asarray(cand),
                       "score": np.where(np.isnan(np.asarray(score, dtype=np.float64)), -np.inf, score)})
    df = df.sort_values(["group", "score"], ascending=[True, False], kind="stable").drop_duplicates(["group", "cand"])
    return df[df.groupby("group", sort=False).cumcount() < k].reset_index(drop=True)


# ----------------------------------------------------------------------------- the notebook's scorer
def _heavy_counts(mol) -> tuple:
    counts: dict = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() > 1:
            counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
    return tuple(sorted(counts.items()))


def score_submission(solution: dict, submission: dict, k: int = K):
    """MRR@k over the solution's molecules from SMILES strings, as competition.md describes the notebook.

    solution: molecule_id -> answer SMILES (several separated by commas are all accepted).
    submission: molecule_id -> guesses separated by ';', best first. Guesses are stripped and empty
    pieces dropped; more than k guesses, or a row with none left, raises. A guess that does not parse
    still occupies its rank. A guess whose heavy-atom element counts differ from every answer is not
    canonicalised (the notebook's gate). A molecule missing from the submission scores 0.
    Returns (mean reciprocal rank, {molecule_id: reciprocal rank}).
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    per = {}
    for mid, answer in solution.items():
        answers = []
        for a in str(answer).split(","):
            mol = Chem.MolFromSmiles(a.strip()) if a.strip() else None
            key = metric_key(a.strip()) if mol is not None else None
            if key:
                answers.append((key, _heavy_counts(mol)))
        if mid not in submission:
            per[mid] = 0.0
            continue
        guesses = [g.strip() for g in str(submission[mid]).split(";")]
        guesses = [g for g in guesses if g]
        if not guesses:
            raise ValueError(f"{mid}: no guess left after removing empty entries")
        if len(guesses) > k:
            raise ValueError(f"{mid}: {len(guesses)} guesses, the limit is {k}")
        rr = 0.0
        for rank, guess in enumerate(guesses, 1):
            mol = Chem.MolFromSmiles(guess)
            if mol is None:
                continue
            heavy = _heavy_counts(mol)
            if not any(heavy == h for _, h in answers):
                continue
            key = metric_key(guess)
            if key and any(key == a for a, _ in answers):
                rr = 1.0 / rank
                break
        per[mid] = rr
    return (float(np.mean(list(per.values()))) if per else float("nan")), per

"""Validate every F2 detector against truth groups. VALIDATION ONLY (labels, RDKit).

    python -m features.f2_qc.validate            # 400-molecule sample -> measured.py + CSVs
    python -m features.f2_qc.validate --library  # larger check on the library slice -> CSV only
    python -m features.f2_qc.validate --fragment-ppm 8   # sample detectors at another tolerance; writes a
                                                         # CSV in the cache and prints the comparison,
                                                         # measured.py is left alone

For each feature tied to a group: P(group | detector fires) against the base
rate among molecules where the detector was observable, the lift, the counts
and the AUC of the raw value. Nothing in compute.py imports this module.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from features.common import chem, sample, vocab
from features.common.paths import SAMPLE_DIR
from features.f2_qc import truth_groups
from features.f2_qc.compute import ALL_NAMES, compute_all
from features.tools import diagnose

CACHE = SAMPLE_DIR / "cache_f2"
HERE = Path(__file__).resolve().parent

LOSS_GROUP = {
    "h2o": "oh_any", "nh3": "nh2_any", "co": "co_source", "co2": "cooh", "ch3_rad": "methoxy_aryl",
    "ch4": "methoxy_aryl", "ch2o": "ch2oh", "ch4o": "methoxy_any", "ch2o2": "cooh_or_lactone",
    "c2h2o": "acetyl_any", "c2h4o2": "acetyl_o", "c2h4": "ethyl_on", "c3h6": "isopropyl",
    "c4h8": "tbu_or_prenyl", "c5h8": "prenyl", "hcn": "n_arom", "ch5n": "n_methyl",
    "c2h7n": "n_dimethyl", "c3h9n": "n_trimethyl", "h2s": "has_S", "ch4s": "has_S", "so2": "so2_any",
    "so3": "sulfate_or_sulfonic", "h2so4": "sulfate", "hpo3": "phosphate", "h3po4": "phosphate",
    "hcl": "has_Cl", "hbr": "has_Br", "hf": "has_F", "hexose": "hex_o", "hexose_h2o": "hex_o",
    "deoxyhexose": "deoxyhexoside", "pentose": "pent_any", "hexuronic": "glucuronide",
    "hexnac": "hexnac", "malonyl": "malonyl", "caffeoyl": "caffeoyl", "coumaroyl": "coumaroyl",
    "feruloyl": "feruloyl", "galloyl": "galloyl", "c2h6o": "ethyl_on", "ch3no": "amide_nh2",
    "c4h8o4": "hexoside_c", "c3h6o3": "hexoside_c", "dihexose": "hex_o", "hex_dhex": "deoxyhexoside",
    "c5h8o2": "c5_unsat_acyl",
}
ION_GROUP = {
    "hex_oxonium": "hex_any", "hex_oxonium_2h2o": "hex_any", "sugar_c4h5o2": "any_sugar",
    "dhex_oxonium": "deoxyhexoside", "dhex_oxonium_h2o": "deoxyhexoside", "pent_oxonium": "pent_any",
    "hexnac_oxonium": "hexnac", "phosphocholine": "phosphocholine", "hydroxybenzyl": "hydroxybenzyl",
    "methoxybenzyl": "methoxybenzyl", "flav_13a_pos": "chromone_57", "caffeoyl_acylium": "caffeoyl",
    "indole_c10h10n": "indole_3c", "indole_c9h8n": "indole_3c", "piperidine_c5h10n": "piperidine",
    "tropane_c8h14n": "tropane", "isoquinoline_c11h14no2": "isoquinoline_thq", "adenine": "adenine",
    "guanine": "purine", "hso4": "sulfate", "so3_rad": "sulfate_or_sulfonic", "po3": "phosphate",
    "h2po4": "phosphate", "bromide": "has_Br", "iodide": "has_I", "quinate": "quinic",
    "quinate_h2o": "quinic", "caffeate": "caffeic_any", "gallate": "gallic_any",
    "flav_13a_neg": "chromone_57", "hex_c6h9o5": "hex_any", "sugar_c5h5o3": "any_sugar",
    "glucuronate_c6h7o6": "glucuronide", "phenoxide": "oh_phenol", "benzoyl_c7h5o": "benzoyl_unsub",
    "feruloyl_acylium": "feruloyl", "coumaroyl_acylium": "coumaroyl", "ferulate": "ferulic_any",
    "coumarate": "coumaric_any",
}
# other features: name -> (group, firing threshold)
OTHER_GROUP = {
    "qc_iso_m2_ratio": ("has_ClBr", 0.15), "qc_iso_frag_m2": ("has_ClBr", 0.25),
    "qc_chain_h2o_n": ("oh_aliph2", 2.0), "qc_chain_co_n": ("oh_phenol", 2.0),
    "qc_chain_sugar_n": ("sugar_o", 1.0), "qc_chain_sugar_mass": ("sugar_o", 1.0),
    "qc_chain_ch2_ladder": ("steroid", 8.0), "qc_ev_nitrogen": ("has_N", 0.5),
    "qc_ev_sulfur": ("has_S", 0.2), "qc_ev_phosphorus": ("has_P", 0.2),
    "qc_ev_halogen": ("has_ClBrI", 0.25), "qc_ev_glycoside": ("any_sugar", 0.3),
    "qc_ev_c_glycoside": ("hexoside_c", 0.1), "qc_ev_acyl": ("acyl_any", 0.3),
    "qc_ev_peptide": ("peptide_bond2", 0.66), "qc_ev_terpenoid": ("steroid", 0.3),
    "qc_ev_aromatic": ("arom_ring", 0.3), "qc_md_neg_share": ("has_heavy", 0.1),
    "qc_md_even_share": ("has_N", 0.3), "qc_sf_need_n_share": ("has_N", 0.2),
    "qc_sf_need_sp_share": ("has_SP", 0.05), "qc_sf_cho_share": ("cho_only", 0.95),
    "qc_sf_explained_share": ("no_halogen", 0.999), "qc_sf_min_n": ("has_N", 1.0),
    "qc_pair_n_losses": ("oh_any", 3.0),
}


def with_derived(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    for e in ("N", "S", "P", "Cl", "Br", "F", "I"):
        t["has_" + e] = t["el_" + e] > 0
    any_ = lambda cols: t[cols].sum(axis=1) > 0
    t["oh_any"] = any_(["oh_aliph", "cooh"])
    t["oh_aliph2"] = t.oh_aliph >= 2
    t["co_source"] = any_(["oh_phenol", "lactone", "ketone"])
    t["cooh_or_lactone"] = any_(["cooh", "lactone"])
    t["tbu_or_prenyl"] = any_(["tert_butyl", "prenyl"])
    t["sulfate_or_sulfonic"] = any_(["sulfate", "sulfonic"])
    t["hex_o"] = any_(["hexoside_o", "hexosyl_ester"])
    t["hex_any"] = any_(["hexoside_o", "hexosyl_ester", "hexoside_c"])
    t["pent_any"] = any_(["pentoside_p", "pentoside_f"])
    t["sugar_o"] = any_(["hexoside_o", "hexosyl_ester", "deoxyhexoside", "pentoside_p", "pentoside_f",
                         "glucuronide"])
    t["any_sugar"] = t.sugar_o | (t.hexoside_c > 0)
    t["acyl_any"] = any_(["acetyl_any", "caffeoyl", "coumaroyl", "feruloyl", "galloyl", "malonyl"])
    t["has_ClBr"] = t.has_Cl | t.has_Br
    t["has_ClBrI"] = t.has_ClBr | t.has_I
    t["has_heavy"] = t.has_S | t.has_P | t.has_ClBrI
    t["has_SP"] = t.has_S | t.has_P
    t["cho_only"] = ~(t.has_N | t.has_heavy | t.has_F)
    t["no_halogen"] = ~(t.has_ClBrI | t.has_F)
    return t


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def lift_row(x: pd.Series, y: pd.Series, threshold: float) -> dict:
    """Precision, base rate and lift of (x >= threshold, or x > 0 when threshold is None)."""
    ok = x.notna().to_numpy()
    v, t = x.to_numpy(dtype="float64")[ok], (y.to_numpy() > 0)[ok]
    fire = v > 0 if threshold is None else v >= threshold
    base = float(t.mean()) if len(t) else float("nan")
    n_fire, n_tp = int(fire.sum()), int((fire & t).sum())
    prec = n_tp / n_fire if n_fire else float("nan")
    strong = v >= 0.3
    return dict(n_obs=int(ok.sum()), n_fire=n_fire, n_pos=int(t.sum()), n_tp=n_tp, base=base, prec=prec,
                lift=prec / base if n_fire and base > 0 else float("nan"),
                recall=n_tp / int(t.sum()) if t.any() else float("nan"),
                n_fire30=int(strong.sum()), prec30=float(t[strong].mean()) if strong.any() else float("nan"),
                auc=_auc(v[t], v[~t]))


def detector_table(feats: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    truth = with_derived(truth).reindex(feats.index)
    rows = []
    for name in feats.columns:
        if name.startswith("qc_nl_"):
            group, thr = LOSS_GROUP.get(name[6:]), None
        elif name.startswith("qc_ion_"):
            group, thr = ION_GROUP.get(name[7:]), None
        else:
            group, thr = OTHER_GROUP.get(name, (None, None))
        x = feats[name]
        row = dict(feature=name, group=group or "", coverage=float(x.notna().mean()))
        if group:
            row.update(lift_row(x, truth[group], thr))
        else:
            ok = x.notna()
            row.update(n_obs=int(ok.sum()), n_fire=int((x[ok] > 0).sum()))
        rows.append(row)
    return pd.DataFrame(rows).set_index("feature")


def _num(x, digits):
    return round(float(x), digits) if np.isfinite(x) else 0.0


def write_measured(table: pd.DataFrame, path: Path) -> None:
    """Pure-data module read by specs.py: sample numbers, plus the library check when it has been run."""
    lib_path = CACHE / "diag_library.csv"
    lib = pd.read_csv(lib_path, index_col=0) if lib_path.exists() else None
    lines = ['"""Generated by features.f2_qc.validate. Do not edit.',
             "",
             "Per feature: coverage, n_obs (molecules where it is not NaN) and n_fire on the 400-molecule",
             "sample; for a detector tied to a truth group also the group, its carriers (n_pos), true",
             "positives (n_tp), base rate, precision, lift and AUC. Keys starting with lib_ are the same",
             "numbers on the 6,000-structure library check (python -m features.f2_qc.validate --library).",
             '"""',
             "MEASURED = {"]
    for name, r in table.iterrows():
        d = dict(coverage=round(float(r.coverage), 4), n_obs=int(r.n_obs), n_fire=int(r.n_fire))
        if r.group:
            d.update(group=r.group, n_pos=int(r.n_pos), n_tp=int(r.n_tp), base=_num(r.base, 4),
                     prec=_num(r.prec, 4), lift=_num(r.lift, 2), auc=_num(r.auc, 3) or 0.5)
            if lib is not None and name in lib.index and isinstance(lib.loc[name].group, str):
                q = lib.loc[name]
                d.update(lib_n_obs=int(q.n_obs), lib_n_fire=int(q.n_fire), lib_n_pos=int(q.n_pos),
                         lib_n_tp=int(q.n_tp), lib_base=_num(q.base, 4), lib_prec=_num(q.prec, 4),
                         lib_lift=_num(q.lift, 2),
                         lib_auc=_num(q.auc, 3) or 0.5)
        lines.append(f"    {name!r}: {d!r},")
    lines.append("}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def continuous_checks(feats: pd.DataFrame, truth: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Checks that are correlations or bounds rather than a group lift."""
    truth = truth.reindex(feats.index)
    out = {}
    lab = labels.set_index("molecule_id").reindex(feats.index)
    theo1, heavy2 = [], []
    for formula in lab.molecular_formula:
        comp = chem.parse_formula(formula)
        theo1.append(chem.isotope_ratios(comp)[0])
        heavy2.append(0.319957 * comp.get("Cl", 0) + 0.972775 * comp.get("Br", 0) + 0.044741 * comp.get("S", 0))
    theo1, heavy2 = np.array(theo1), np.array(heavy2)
    x = feats.qc_iso_m1_ratio.to_numpy(dtype="float64")
    ok = np.isfinite(x)
    t = x[ok] / theo1[ok]
    out["m1_n"] = int(ok.sum())
    out["m1_spearman_theory"] = float(spearmanr(x[ok], theo1[ok])[0])
    out["m1_transmission_q"] = np.quantile(t, [0.05, 0.25, 0.5, 0.75, 0.95]).round(3).tolist()
    out["m1_carbon_median_rel_err"] = float(np.median(np.abs(x[ok] / 0.010816 - truth.el_C[ok]) / truth.el_C[ok]))
    c = feats.qc_iso_c_est.to_numpy(dtype="float64")
    okc = np.isfinite(c)
    out["c_est_n"] = int(okc.sum())
    if okc.any():
        out["c_est_median_rel_err"] = float(np.median(np.abs(c[okc] - truth.el_C[okc]) / truth.el_C[okc]))
        both = okc & ok
        out["c_est_raw_rel_err_same_rows"] = float(np.median(np.abs(x[both] / 0.010816 - truth.el_C[both]) / truth.el_C[both]))
        out["c_est_spearman"] = float(spearmanr(c[okc], truth.el_C[okc])[0])
        out["raw_spearman_same_rows"] = float(spearmanr(x[both], truth.el_C[both])[0])
    x2 = feats.qc_iso_m2_ratio.to_numpy(dtype="float64")
    hal = heavy2 > 0.2
    ok2 = np.isfinite(x2)
    out["m2_halogen_n"] = int((hal & ok2).sum())
    out["m2_transmission_q_halogen"] = np.quantile(x2[hal & ok2] / heavy2[hal & ok2], [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist() if (hal & ok2).any() else []
    for name, el in (("qc_sf_min_n", "el_N"), ("qc_sf_min_o", "el_O"), ("qc_sf_min_c", "el_C")):
        v = feats[name].to_numpy(dtype="float64")
        okv = np.isfinite(v)
        out[name + "_violations"] = f"{int((v[okv] > truth[el][okv]).sum())} of {int(okv.sum())}"
        out[name + "_spearman"] = float(spearmanr(v[okv], truth[el][okv])[0])
    hc = (truth.el_H / truth.el_C).to_numpy()
    v = feats.qc_md_rmd_wmean.to_numpy(dtype="float64")
    okv = np.isfinite(v)
    out["rmd_spearman_H_per_C"] = float(spearmanr(v[okv], hc[okv])[0])
    n_sug = truth[["hexoside_o", "hexosyl_ester", "deoxyhexoside", "pentoside_p", "pentoside_f", "glucuronide"]].sum(axis=1)
    v = feats.qc_chain_sugar_n.to_numpy(dtype="float64")
    okv = np.isfinite(v)
    out["sugar_n_spearman_units"] = float(spearmanr(v[okv], n_sug[okv])[0])
    out["sugar_n_exact_when_fired"] = f"{int(((v == n_sug) & (v > 0)).sum())} of {int((v > 0).sum())}"
    v = feats.qc_chain_h2o_n.to_numpy(dtype="float64")
    okv = np.isfinite(v)
    out["h2o_n_spearman_oh_aliph"] = float(spearmanr(v[okv], truth.oh_aliph[okv])[0])
    return out


def run_sample() -> None:
    t0 = time.time()
    feats = compute_all(sample.load_queries())
    dt = time.time() - t0
    CACHE.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(CACHE / "features_all.parquet")
    truth, labels = truth_groups.load(), sample.load_labels()
    table = detector_table(feats, truth)
    basic = diagnose.basic_stats(feats)
    ks = diagnose.source_shift(feats, labels)
    full = table.join(basic[["n_unique", "frac_zero", "mean", "std", "p50", "p99"]]).join(ks)
    full.to_csv(CACHE / "diag_sample.csv")
    diagnose.redundancy(feats).to_csv(CACHE / "diag_redundancy.csv", index=False)
    write_measured(table, HERE / "measured.py")
    checks = continuous_checks(feats, with_derived(truth), labels)
    pd.Series(checks).to_json(CACHE / "diag_continuous.json", indent=1)
    pd.set_option("display.width", 250, "display.max_rows", 400)
    cols = ["group", "coverage", "n_obs", "n_fire", "n_pos", "n_tp", "base", "prec", "lift", "recall",
            "prec30", "auc", "ks_np_vs_e180"]
    print(full[cols].round(3).to_string())
    print(pd.read_csv(CACHE / "diag_redundancy.csv").to_string())
    for k, v in checks.items():
        print(f"{k}: {v}")
    print(f"compute: {dt:.1f} s for {len(feats)} molecules ({1000 * dt / len(feats):.1f} ms each)")


def library_frame(max_structures: int = 6000, per_structure: int = 6, seed: int = 20261009):
    """Pseudo-queries from the library slice: high-resolution rows, test adducts only."""
    import pyarrow.parquet as pq

    path = SAMPLE_DIR / "library.parquet"
    meta = pq.read_table(path, columns=["inchikey14", "ingest_lib", "adduct", "instrument_type",
                                         "normalized_smiles", "molecular_formula"]).to_pandas()
    inst = meta.instrument_type.fillna("").str.lower()
    hires = inst.str.contains("tof|orbitrap|qft|itft|hybrid ft|maxis|q-exactive|qe", regex=True)
    ok = hires & meta.adduct.isin(chem.TEST_ADDUCTS)
    meta = meta[ok]
    rng = np.random.default_rng(seed)
    keys = meta.inchikey14.drop_duplicates()
    keys = keys.iloc[rng.permutation(len(keys))[:max_structures]]
    meta = meta[meta.inchikey14.isin(set(keys))]
    meta = meta.groupby("inchikey14", sort=False, group_keys=False).apply(
        lambda g: g.iloc[rng.permutation(len(g))[:per_structure]])
    rows = np.sort(meta.index.to_numpy())
    cols = ["ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct", "ionization_mode",
            "instrument_type", "precursor_mz", "collision_energy_ev", "inchikey14", "row_id"]
    tab = pq.read_table(path, columns=cols).take(rows).to_pandas()
    tab = tab.rename(columns={"inchikey14": "molecule_id", "row_id": "spectrum_id"})
    labels = meta.loc[rows, ["inchikey14", "normalized_smiles", "molecular_formula", "ingest_lib"]].drop_duplicates("inchikey14")
    return tab, labels


def run_library() -> None:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    tab, labels = library_frame()
    print(f"library frame: {len(tab)} spectra, {tab.molecule_id.nunique()} structures, {time.time() - t0:.0f} s")
    t0 = time.time()
    feats = compute_all(tab)
    print(f"compute: {time.time() - t0:.0f} s")
    patt = {k: Chem.MolFromSmarts(v) for k, v in truth_groups.GROUPS.items()}
    rows = []
    for r in labels.itertuples():
        mol = Chem.MolFromSmiles(r.normalized_smiles)
        if mol is None:
            continue
        comp = chem.parse_formula(r.molecular_formula)
        d = {"molecule_id": r.inchikey14}
        for k, p in patt.items():
            d[k] = len(mol.GetSubstructMatches(p))
        for el in truth_groups.ELEMENTS:
            d["el_" + el] = comp.get(el, 0)
        rows.append(d)
    truth = pd.DataFrame(rows).set_index("molecule_id")
    feats = feats.loc[feats.index.intersection(truth.index)]
    table = detector_table(feats, truth)
    table.to_csv(CACHE / "diag_library.csv")
    sample_csv = CACHE / "diag_sample.csv"
    if sample_csv.exists():
        write_measured(pd.read_csv(sample_csv, index_col=0, keep_default_na=False, na_values=[""]).assign(
            group=lambda t: t.group.fillna("")), HERE / "measured.py")
    feats.to_parquet(CACHE / "features_library.parquet")
    truth.to_parquet(CACHE / "truth_library.parquet")
    pd.set_option("display.width", 250, "display.max_rows", 400)
    cols = ["group", "coverage", "n_obs", "n_fire", "n_pos", "n_tp", "base", "prec", "lift", "recall",
            "prec30", "auc"]
    print(table[cols].round(3).to_string())


def run_tolerance(fragment_ppm: float) -> pd.DataFrame:
    """Dictionary detectors on the sample at another fragment tolerance, against the defaults."""
    q, truth = sample.load_queries(), truth_groups.load()
    base = detector_table(compute_all(q), truth)
    alt = detector_table(compute_all(q, chem.MassTol(fragment_ppm=fragment_ppm)), truth)
    alt.to_csv(CACHE / f"diag_sample_ppm{fragment_ppm:g}.csv")
    d = base.index[base.index.str.startswith(("qc_nl_", "qc_ion_")) & (base.group != "")]
    both = pd.DataFrame({"fires_default": base.loc[d, "n_fire"], "fires_alt": alt.loc[d, "n_fire"],
                         "tp_default": base.loc[d, "n_tp"], "tp_alt": alt.loc[d, "n_tp"]})
    changed = both[(both.fires_default != both.fires_alt) | (both.tp_default != both.tp_alt)]
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(f"dictionary detectors with a truth group: {len(d)}; changed at {fragment_ppm:g} ppm: {len(changed)}")
    print(changed.astype(int).to_string())
    for name, t in (("10 ppm (default)", base), (f"{fragment_ppm:g} ppm", alt)):
        fires, tp, pos = t.loc[d, "n_fire"].sum(), t.loc[d, "n_tp"].sum(), t.loc[d, "n_pos"].sum()
        print(f"  {name}: {int(fires)} fires, {int(tp)} true, pooled precision {tp / fires:.4f}, pooled recall {tp / pos:.4f}")
    other = [n for n in base.index if n not in d and base.at[n, "group"] != ""]
    cmp = pd.DataFrame({"auc_default": base.loc[other, "auc"], "auc_alt": alt.loc[other, "auc"],
                        "prec_default": base.loc[other, "prec"], "prec_alt": alt.loc[other, "prec"]})
    print(cmp[(cmp.auc_default - cmp.auc_alt).abs() > 0.0005].round(4).to_string())
    return alt


if __name__ == "__main__":
    if "--fragment-ppm" in sys.argv:
        run_tolerance(float(sys.argv[sys.argv.index("--fragment-ppm") + 1]))
    elif "--library" in sys.argv:
        run_library()
    else:
        run_sample()

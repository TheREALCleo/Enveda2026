"""Validate the dictionary detectors on real carriers drawn from ALL training structures.

VALIDATION ONLY (labels, RDKit-derived counts). Nothing in compute.py imports this module.

    python -m features.f2_qc.validate_carriers           # writes validation_carriers.csv + measured_carriers.py
    python -m features.f2_qc.validate_carriers --tag ppm8  # the same table from carrier_qc_ppm8.parquet (made by
                                                           # features.tools.build_carriers.stage_qc at another
                                                           # tolerance); written to the cache only
    python -m features.f2_qc.validate_carriers --sample-sources  # writes validation_sample_sources.csv: fires on
                                                           # the 400-molecule sample by query source, carriers
                                                           # and non-carriers (the natural-product false-fire rate)

The 400-molecule sample has no or almost no carrier of several chemistries (sulfate, phosphate,
N-acetylhexosamine, malonyl, glucuronide, ...). This module reads a case-control set built by a
bounded pass over train.parquet (2026-10-09, seed 20261010; builder kept with the run record):

  data/fe_sample/cache_loose/struct_census.parquet     F3 substructure counts (features.f3_cs) of all
                                                       275,810 training structures + spectra counts
  data/fe_sample/cache_loose/carrier_molecules.parquet 6,721 pseudo-molecules: per instrument class
                                                       1,200 random controls plus up to 150 (named
                                                       chemistries) or 50 carriers per group
  data/fe_sample/cache_loose/carrier_qc_base.parquet   compute_all() on their 42,169 spectra

A pseudo-molecule is one training structure seen through one source library and one instrument
class, test adducts only, at most 16 spectra. Instrument classes: 'tims' (timsTOF; the hidden
test's instrument) and 'hr' (every other high-resolution analyser: Orbitrap, FT, QTOF).

Design and estimator. Carriers are enriched, so a raw precision would be meaningless. Per
detector, group and class:
  recall     fires among ALL selected carriers of the group where the detector was observable
  fpr        fires among the RANDOM CONTROLS that do not carry the group (a random sample of the
             class population)
  base       share of carriers in the class population (all training structures with spectra of
             that class, test adduct, formula mass 157-1159 Da); for negative-mode ions the
             population is restricted to structures with a negative-mode spectrum
  precision  recall * base / (recall * base + fpr * (1 - base))      (Bayes, at the census base rate)
  lift       precision / base
"fires" means strength > 0, as in validate.py. The *_30 columns use strength >= 0.3.
Groups are F3's definitions as F4's evidence map uses them (evmap.ENTRIES producers); a few
detectors are also scored against a looser yardstick (prefix L_) where F2's own truth group is
wider than F3's (free acids as well as esters, nortropanes, non-aromatic C-glycosides).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from features.common import sample
from features.common.paths import SAMPLE_DIR
from features.f4_pm.evmap import ENTRIES

CACHE = SAMPLE_DIR / "cache_loose"
HERE = Path(__file__).resolve().parent
MASS_RANGE = (157.0, 1159.0)
CLASSES = ("tims", "hr")
# detector -> extra (looser) truth definitions: column of the census table, or a callable on it
EXTRA_GROUPS = {
    "qc_ion_gallate": ("L_galloyl",), "qc_nl_galloyl": ("L_galloyl",),
    "qc_ion_caffeate": ("L_caffeoyl",), "qc_ion_caffeoyl_acylium": ("L_caffeoyl",), "qc_nl_caffeoyl": ("L_caffeoyl",),
    "qc_nl_feruloyl": ("L_feruloyl",), "qc_nl_coumaroyl": ("L_coumaroyl",),
    "qc_ion_tropane_c8h14n": ("L_tropane",), "qc_nl_c4h8o4": ("L_hexoside_c",), "qc_nl_c3h6o3": ("L_hexoside_c",),
    "qc_nl_hexuronic": ("L_glucuronide",), "qc_ion_glucuronate_c6h7o6": ("L_glucuronide",),
    "qc_nl_malonyl": ("L_malonyl",), "qc_ion_hso4": ("L_sulfate", "el_S"), "qc_nl_so3": ("el_S",),
    "qc_nl_h2so4": ("el_S",), "qc_ion_so3_rad": ("el_S",), "qc_nl_so2": ("el_S",),
    "qc_nl_hpo3": ("el_P",), "qc_nl_h3po4": ("el_P",), "qc_ion_po3": ("el_P",), "qc_ion_h2po4": ("el_P",),
    "qc_ion_phosphocholine": ("L_choline",), "qc_nl_c3h9n": ("L_n_trimethyl",), "qc_nl_c5h8": ("L_prenyl",),
    "qc_nl_c4h8": ("L_prenyl",),
    "qc_ion_feruloyl_acylium": ("L_feruloyl",), "qc_ion_ferulate": ("L_feruloyl",),
    "qc_ion_coumaroyl_acylium": ("L_coumaroyl",), "qc_ion_coumarate": ("L_coumaroyl",),
}
# non-dictionary features: name -> (census column or tuple of columns (any), firing threshold)
OTHER = {
    "qc_ev_c_glycoside": (("cs_n_hexoside_c",), 0.1), "qc_ev_sulfur": (("el_S",), 0.2),
    "qc_ev_phosphorus": (("el_P",), 0.2), "qc_ev_glycoside": (("cs_n_sugar_any",), 0.3),
    "qc_ev_acyl": (("cs_n_acetyl_ester", "cs_n_n_acetyl", "cs_n_malonyl_ester", "cs_n_caffeoyl_ester",
                    "cs_n_coumaroyl_ester", "cs_n_feruloyl_ester", "cs_n_galloyl_ester"), 0.3),
    "qc_chain_sugar_mass": (("cs_n_hexoside_o", "cs_n_deoxyhexoside", "cs_n_pentoside", "cs_n_glucuronide"), 1.0),
    "qc_sf_need_sp_share": (("el_S", "el_P"), 0.05),
}
NEGATIVE_ONLY = {"qc_ion_" + k for k in ("hso4", "so3_rad", "po3", "h2po4", "bromide", "iodide", "quinate",
                                           "quinate_h2o", "caffeate", "gallate", "flav_13a_neg", "hex_c6h9o5",
                                           "sugar_c5h5o3", "glucuronate_c6h7o6", "phenoxide", "ferulate", "coumarate")}


def entry_mask(key: str, counts: pd.DataFrame) -> pd.Series:
    """Structures that carry the producers of one evidence-map entry (F4's 'agree' condition)."""
    ent = ENTRIES[key]
    cols = [f"cs_n_{p}" for p in ent.producers]
    if ent.mode == "all":
        return (counts[cols].min(axis=1) >= ent.min_count)
    return counts[cols].sum(axis=1) >= ent.min_count


def load(tag: str = "base"):
    census = pd.read_parquet(CACHE / "struct_census.parquet")
    mols = pd.read_parquet(CACHE / "carrier_molecules.parquet").set_index("molecule_id")
    qc = pd.read_parquet(CACHE / f"carrier_qc_{tag}.parquet").reindex(mols.index)
    mass = sample.load_structures().set_index("inchikey14").mono_mass.reindex(census.index)
    census = census[mass.between(*MASS_RANGE).to_numpy()]
    return census, mols, qc


def _stats(x: np.ndarray, carrier: np.ndarray, control: np.ndarray, base: float, thr) -> dict:
    ok = np.isfinite(x)
    fire = np.where(ok, x, 0.0) > 0 if thr is None else np.where(ok, x, -np.inf) >= thr
    strong = np.where(ok, x, 0.0) >= (0.3 if thr is None else thr)
    car, ctl = carrier & ok, control & ~carrier & ok
    n_car, n_ctl = int(car.sum()), int(ctl.sum())
    tp, fp = int((fire & car).sum()), int((fire & ctl).sum())
    tp30, fp30 = int((strong & car).sum()), int((strong & ctl).sum())
    out = dict(carriers_obs=n_car, tp=tp, recall=tp / n_car if n_car else np.nan,
               controls_obs=n_ctl, fp=fp, fpr=fp / n_ctl if n_ctl else np.nan, base=base,
               tp_30=tp30, fp_30=fp30,
               med_strength_tp=float(np.median(x[fire & car])) if tp else np.nan,
               med_strength_fp=float(np.median(x[fire & ctl])) if fp else np.nan)
    for tag, a, b in (("", tp, fp), ("_30", tp30, fp30)):
        rec = a / n_car if n_car else np.nan
        fpr = b / n_ctl if n_ctl else np.nan
        den = rec * base + fpr * (1.0 - base) if np.isfinite(rec) and np.isfinite(fpr) else np.nan
        prec = rec * base / den if den and np.isfinite(den) and den > 0 else np.nan
        out["precision" + tag] = prec
        out["lift" + tag] = prec / base if np.isfinite(prec) and base > 0 else np.nan
    # one-sided 95% upper bound on fpr when no control fired (rule of three), for honest lifts
    out["fpr_upper95"] = (3.0 / n_ctl if fp == 0 else np.nan) if n_ctl else np.nan
    return out


def table(tag: str = "base") -> pd.DataFrame:
    census, mols, qc = load(tag)
    key_counts = census.reindex(mols.inchikey14.to_numpy())
    key_counts.index = mols.index
    rows = []
    jobs = []
    for key in ENTRIES:              # live map: producers as revised on 2026-10-09
        name = "qc_" + key
        jobs.append((name, "+".join(ENTRIES[key].producers) + ("" if ENTRIES[key].min_count == 1 else f">={ENTRIES[key].min_count}")
                     + ("(all)" if ENTRIES[key].mode == "all" else ""), lambda c, k=key: entry_mask(k, c), None))
        for extra in EXTRA_GROUPS.get(name, ()):
            jobs.append((name, extra, lambda c, e=extra: c[e] > 0, None))
    for name, (cols, thr) in OTHER.items():
        jobs.append((name, "|".join(cols), lambda c, cc=cols: c[list(cc)].sum(axis=1) > 0, thr))
    for name, group, fn, thr in jobs:
        if name not in qc.columns:
            continue
        x_all = qc[name].to_numpy(dtype="float64")
        for cls in CLASSES:
            in_cls = (mols.cls == cls).to_numpy()
            pop = census[census["n_" + cls] > 0]
            if name in NEGATIVE_ONLY:
                pop = pop[pop[f"n_{cls}_neg"] > 0]
            pop_car = fn(pop)
            base = float(pop_car.mean()) if len(pop) else np.nan
            carrier = fn(key_counts).to_numpy() & in_cls
            control = mols.is_control.to_numpy() & in_cls
            row = dict(feature=name, group=group, cls=cls, pop_structures=len(pop), pop_carriers=int(pop_car.sum()))
            row.update(_stats(np.where(in_cls, x_all, np.nan), carrier, control, base, thr))
            rows.append(row)
    return pd.DataFrame(rows)


def write_measured(t: pd.DataFrame, path: Path) -> None:
    """Pure-data module read by specs.py: carrier-set numbers per detector (F3 group definition only)."""
    first = t.drop_duplicates(["feature", "cls"], keep="first")
    lines = ['"""Generated by features.f2_qc.validate_carriers. Do not edit.',
             "",
             "Per dictionary detector and instrument class ('tims' = timsTOF, 'hr' = other high-resolution",
             "instruments): carriers of the producing group (F3 definition used by F4's evidence map) among the",
             "selected pseudo-molecules where the detector was observable (n_car), how many fired (n_tp), fires",
             "among random non-carrier controls (n_fp of n_ctl), the base rate in the class population and the",
             "precision and lift at that base rate. Case-control set from all training structures, seed 20261010.",
             '"""',
             "CARRIERS = {"]
    for name, sub in first.groupby("feature", sort=False):
        d = {}
        for r in sub.itertuples():
            num = lambda v, k: round(float(v), k) if np.isfinite(v) else None
            d[r.cls] = dict(group=r.group, n_car=int(r.carriers_obs), n_tp=int(r.tp), n_ctl=int(r.controls_obs),
                            n_fp=int(r.fp), base=num(r.base, 5), prec=num(r.precision, 4), lift=num(r.lift, 1),
                            pop_carriers=int(r.pop_carriers))
        lines.append(f"    {name!r}: {d!r},")
    lines.append("}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def sample_sources() -> pd.DataFrame:
    """Fires on the 400-molecule sample by query source, for carriers and non-carriers of each entry's producers.

    The carrier table takes its false-positive rate from random training structures, which on timsTOF are almost
    all Enveda-180 compounds. The hidden test is natural products, where coincidental losses and ions are
    commoner. This table gives that rate on the 200 enveda-np-examples sample molecules next to the 200
    Enveda-180 ones (F3 counts on the label structure; labels are read for validation only).
    """
    from features.common.chem import DEFAULT_TOL
    from features.f2_qc import compute as f2
    from features.f3_cs import compute as f3cs
    spectra, labels = sample.load_queries(), sample.load_labels()
    qc = f2.compute(spectra, DEFAULT_TOL)
    truth = pd.DataFrame({"cand_key": labels.molecule_id.to_numpy(), "smiles": labels.normalized_smiles.to_numpy()})
    counts = f3cs.compute(truth)
    counts = counts[~counts.index.duplicated()].reindex(truth.cand_key.to_numpy()).fillna(0)
    src = labels.set_index("molecule_id").source_lib.reindex(counts.index)
    rows = []
    for key, ent in ENTRIES.items():
        name = "qc_" + key
        if name not in qc.columns:
            continue
        has = entry_mask(key, counts)
        x = qc[name].reindex(counts.index)
        for lib in sorted(src.unique()):
            m = (src == lib) & x.notna()
            car, non = m & has, m & ~has
            rows.append(dict(feature=name, group="+".join(ent.producers), source=lib, observable=int(m.sum()),
                             carriers=int(car.sum()), carriers_firing=int((x[car] > 0).sum()),
                             non_carriers=int(non.sum()), non_carriers_firing=int((x[non] > 0).sum())))
    return pd.DataFrame(rows)


def main(argv=()):
    if "--sample-sources" in argv:
        s = sample_sources()
        s.to_csv(HERE / "validation_sample_sources.csv", index=False)
        for lib, d in s.groupby("source"):
            print(f"{lib}: {d.feature.nunique()} detectors; non-carriers firing {d.non_carriers_firing.sum():,} of "
                  f"{d.non_carriers.sum():,} molecule-detector pairs ({100 * d.non_carriers_firing.sum() / d.non_carriers.sum():.2f}%); "
                  f"carriers firing {d.carriers_firing.sum():,} of {d.carriers.sum():,}")
        print(f"wrote {HERE / 'validation_sample_sources.csv'}")
        return
    tag = argv[argv.index("--tag") + 1] if "--tag" in argv else "base"
    t = table(tag)
    cols = ["feature", "group", "cls", "pop_structures", "pop_carriers", "base", "carriers_obs", "tp", "recall",
            "controls_obs", "fp", "fpr", "fpr_upper95", "precision", "lift", "tp_30", "fp_30", "precision_30", "lift_30",
            "med_strength_tp", "med_strength_fp"]
    out = t[cols].copy()
    for c in ("base", "recall", "fpr", "fpr_upper95", "precision", "precision_30"):
        out[c] = out[c].round(5)
    for c in ("lift", "lift_30", "med_strength_tp", "med_strength_fp"):
        out[c] = out[c].round(2)
    if tag != "base":
        out.to_csv(CACHE / f"validation_carriers_{tag}.csv", index=False)
        print(f"wrote {CACHE / f'validation_carriers_{tag}.csv'}")
        return
    out.to_csv(HERE / "validation_carriers.csv", index=False)
    write_measured(t, HERE / "measured_carriers.py")
    pd.set_option("display.width", 300, "display.max_rows", 600, "display.max_colwidth", 44)
    show = ["feature", "group", "cls", "pop_carriers", "base", "carriers_obs", "tp", "recall", "controls_obs", "fp", "fpr",
            "precision", "lift", "tp_30", "fp_30", "lift_30"]
    print(out[show].to_string(index=False))


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])

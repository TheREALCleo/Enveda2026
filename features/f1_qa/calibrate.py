"""Precursor calibration on the local sample, for F4 (interface file calibration.json).

    python -m features.f1_qa.calibrate

Uses the sample LABELS (allowed for calibration; feature code never does) to
measure observed - theoretical precursor m/z per adduct. Writes

  calibration.json          {adduct: {offset_ppm, mad_ppm, n, ...}}  (top-level keys are adducts only)
  calibration_detail.json   per polarity and per source, drift with m/z, the label-free polarity gap

Unit of analysis: one (molecule, adduct) pair, represented by the median
precursor m/z of its spectra, because spectra of one pair share almost the same
precursor value and are not independent. `n` counts pairs; `n_spectra` rows.

`polarity_gap(spectra)` needs no labels and can be run on the hidden test: it
measures neutral mass from positive adducts minus neutral mass from negative
adducts for molecules that have both.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from features.common import chem

HERE = Path(__file__).resolve().parent


def _mad(x: np.ndarray) -> float:
    return float(np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def _summary(ppm: np.ndarray, mda: np.ndarray) -> dict:
    return dict(offset_ppm=round(float(np.median(ppm)), 3), mad_ppm=round(_mad(ppm), 3),
                offset_mda=round(float(np.median(mda)), 4), mad_mda=round(_mad(mda), 4),
                p05_ppm=round(float(np.quantile(ppm, 0.05)), 2), p95_ppm=round(float(np.quantile(ppm, 0.95)), 2),
                n=int(len(ppm)))


def pair_errors(spectra: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """One row per (molecule, adduct): median precursor m/z against the label mass."""
    lab = labels.set_index("molecule_id")
    g = (spectra.groupby(["molecule_id", "adduct", "ionization_mode"], sort=False)
         .precursor_mz.agg(["median", "size"]).reset_index())
    g["mono_mass"] = g.molecule_id.map(lab.mono_mass)
    g["source_lib"] = g.molecule_id.map(lab.source_lib)
    g["theo"] = [chem.ion_mz(m, a) for m, a in zip(g.mono_mass, g.adduct)]
    g["mda"] = (g["median"] - g.theo) * 1e3
    g["ppm"] = (g["median"] - g.theo) / g.theo * 1e6
    return g.rename(columns={"median": "precursor_mz", "size": "n_spectra"})


def polarity_gap(spectra: pd.DataFrame) -> dict:
    """Label-free: positive-adduct neutral mass minus negative-adduct neutral mass per molecule.

    A value near +0.55 mDa (the electron mass) means positive-mode m/z carry the
    offset seen in the sample; near 0 means they do not.
    """
    rows = []
    for mid, sub in spectra.groupby("molecule_id", sort=False):
        est = {1: [], -1: []}
        for adduct, pm in sub.groupby("adduct").precursor_mz.median().items():
            try:
                ad = chem.parse_adduct(adduct)
            except ValueError:
                continue
            est[1 if ad.charge > 0 else -1].append(ad.neutral_mass(float(pm)))
        if est[1] and est[-1]:
            pos, neg = float(np.median(est[1])), float(np.median(est[-1]))
            rows.append(((pos - neg) * 1e3, (pos - neg) / neg * 1e6))
    if not rows:
        return dict(n=0, gap_mda=float("nan"), mad_mda=float("nan"), gap_ppm=float("nan"))
    arr = np.asarray(rows)
    return dict(n=int(len(arr)), gap_mda=round(float(np.median(arr[:, 0])), 4), mad_mda=round(_mad(arr[:, 0]), 4),
                gap_ppm=round(float(np.median(arr[:, 1])), 3))


def main() -> None:
    from features.common import sample

    spectra, labels = sample.load_queries(), sample.load_labels()
    err = pair_errors(spectra, labels)

    table = {}
    for adduct in chem.TEST_ADDUCTS:
        sub = err[err.adduct.eq(adduct)]
        if len(sub) == 0:
            continue
        entry = _summary(sub.ppm.to_numpy(), sub.mda.to_numpy())
        entry["n_spectra"] = int(sub.n_spectra.sum())
        entry["reliable"] = bool(len(sub) >= 20)
        table[adduct] = entry
    (HERE / "calibration.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")

    detail = {"unit": "one (molecule, adduct) pair; median precursor m/z of its spectra",
              "sample": "400 pseudo-molecules, 200 enveda-np-examples + 200 enveda-180, seed 20261009",
              "by_polarity": {}, "by_polarity_source": {}, "drift": {}}
    for pol, sub in err.groupby("ionization_mode"):
        detail["by_polarity"][pol] = _summary(sub.ppm.to_numpy(), sub.mda.to_numpy())
        # drift: is the error constant in ppm or constant in Da?
        x = sub.precursor_mz.to_numpy()
        slope_ppm = np.polyfit(x, sub.ppm.to_numpy(), 1)[0] * 100.0      # ppm per 100 m/z
        slope_mda = np.polyfit(x, sub.mda.to_numpy(), 1)[0] * 100.0      # mDa per 100 m/z
        from scipy.stats import spearmanr
        detail["drift"][pol] = dict(
            slope_ppm_per_100mz=round(float(slope_ppm), 4), slope_mda_per_100mz=round(float(slope_mda), 4),
            spearman_ppm_vs_mz=round(float(spearmanr(x, sub.ppm).statistic), 3),
            spearman_mda_vs_mz=round(float(spearmanr(x, sub.mda).statistic), 3),
            # residual spread after removing a constant ppm offset or a constant Da offset, both in ppm
            resid_mad_ppm_const_ppm=round(_mad(sub.ppm.to_numpy()), 3),
            resid_mad_ppm_const_mda=round(_mad(((sub.mda - sub.mda.median()) / x * 1e3).to_numpy()), 3),
            by_mz_tercile={f"{lo:.0f}-{hi:.0f}": _summary(t.ppm.to_numpy(), t.mda.to_numpy())
                           for (lo, hi), t in ((q, sub[(x >= q[0]) & (x <= q[1])]) for q in zip(
                               np.quantile(x, [0, 1 / 3, 2 / 3]), np.quantile(x, [1 / 3, 2 / 3, 1])))})
    for (pol, src), sub in err.groupby(["ionization_mode", "source_lib"]):
        detail["by_polarity_source"][f"{pol}|{src}"] = _summary(sub.ppm.to_numpy(), sub.mda.to_numpy())
    detail["polarity_gap_label_free"] = polarity_gap(spectra)
    detail["polarity_gap_label_free_by_source"] = {
        src: polarity_gap(spectra[spectra.molecule_id.isin(labels.molecule_id[labels.source_lib.eq(src)])])
        for src in sorted(labels.source_lib.unique())}
    (HERE / "calibration_detail.json").write_text(json.dumps(detail, indent=2) + "\n", encoding="utf-8")

    print(pd.DataFrame(table).T.to_string())
    print(json.dumps({k: detail[k] for k in ("by_polarity", "by_polarity_source", "polarity_gap_label_free",
                                             "polarity_gap_label_free_by_source")}, indent=1))
    for pol, d in detail["drift"].items():
        print(pol, {k: v for k, v in d.items() if k != "by_mz_tercile"})
        for k, v in d["by_mz_tercile"].items():
            print("   m/z", k, {kk: v[kk] for kk in ("offset_ppm", "offset_mda", "n")})


if __name__ == "__main__":
    main()

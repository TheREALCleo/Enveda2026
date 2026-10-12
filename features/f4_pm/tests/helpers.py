"""Builders for synthetic test-schema spectra and F1 / F2 / F3 stand-in frames."""
from __future__ import annotations

import numpy as np
import pandas as pd

from features.common import chem

COLUMNS = ["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity",
           "adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_orig",
           "collision_energy_ev", "collision_energy_orig_units"]


def ion_mz(formula: str, sign: int = 1) -> float:
    """m/z of a singly charged ion whose composition is `formula`."""
    return chem.formula_mass(formula) - sign * chem.ELECTRON


def spectrum(mid, adduct, neutral_formula, peaks, ce=(20.0,), ppm=0.0, sid=None, precursor_mz=None):
    """One row. peaks: [(m/z, relative intensity)]. ppm shifts the precursor from theory."""
    pmz = precursor_mz if precursor_mz is not None else \
        chem.ion_mz(chem.formula_mass(neutral_formula), adduct) * (1 + ppm * 1e-6)
    mzs = [float(m) for m, _ in peaks]
    its = [float(i) for _, i in peaks]
    return dict(molecule_id=mid, spectrum_id=sid or f"{mid}_{adduct}_{ce}", ms2_mzs=mzs,
                ms2_normalized_intensities=its, base_peak_intensity=1e5, adduct=adduct,
                ionization_mode="positive" if adduct.endswith("+") else "negative",
                instrument_type="timsTOF", precursor_mz=pmz,
                collision_energy_orig=None if ce is None else str(list(ce)),
                collision_energy_ev=None if ce is None else list(ce), collision_energy_orig_units="eV")


def frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLUMNS)


def pairs(rows) -> pd.DataFrame:
    """rows: [(molecule_id, cand_key, smiles, formula or None)]."""
    df = pd.DataFrame(rows, columns=["molecule_id", "cand_key", "smiles", "formula"])
    return df if df.formula.notna().any() else df.drop(columns="formula")


def qc_frame(rows: dict) -> pd.DataFrame:
    """rows: molecule_id -> {column: value}."""
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("molecule_id")


def cs_frame(rows: dict) -> pd.DataFrame:
    """rows: cand_key -> {column: value}; absent columns become 0 for listed candidates."""
    return pd.DataFrame.from_dict(rows, orient="index").fillna(0.0).rename_axis("cand_key")


QUERCETIN = "C15H10O7"
# even-electron fragment ions of protonated quercetin, as formulas of the ions
QUERCETIN_FRAGS = [("C15H9O6", 0.2), ("C14H9O5", 0.3), ("C13H9O4", 0.5), ("C7H5O4", 1.0), ("C7H5O3", 0.4)]


def quercetin_peaks(shift_mda: float = 0.0):
    return [(ion_mz(f) + shift_mda * 1e-3, i) for f, i in QUERCETIN_FRAGS]


FLAT_CAL = {a: {"offset_ppm": 0.0, "mad_ppm": 0.6745, "n": 100, "reliable": True}
            for a in ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+CH2O2-H]-")}

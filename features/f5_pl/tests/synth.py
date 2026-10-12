"""Synthetic molecules, spectra and libraries with known answers (no competition data)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from features.common import chem
from features.common.paths import metric_key

SAL = ("O=C(O)c1ccccc1O", "C7H6O3")        # salicylic acid
HB3 = ("O=C(O)c1cccc(O)c1", "C7H6O3")      # isomer
HB4 = ("O=C(O)c1ccc(O)cc1", "C7H6O3")      # isomer
MSAL = ("COC(=O)c1ccccc1O", "C8H8O3")      # methyl salicylate
ESAL = ("CCOC(=O)c1ccccc1O", "C9H10O3")    # ethyl salicylate = MSAL + CH2
TEA = ("CCN(CC)CC", "C6H15N")
NON = ("CCCCCCCCCN", "C9H21N")
CH2 = chem.formula_mass("CH2")

S_SAL = ([65.04, 93.03, 121.03], [0.3, 0.6, 1.0])
S_HB3 = ([65.04, 95.05, 111.04], [1.0, 0.5, 0.2])
S_HB4 = ([65.04, 93.03, 111.04], [0.2, 0.3, 1.0])
S_MSAL = ([65.04, 92.02, 121.03, 135.04], [0.2, 0.5, 1.0, 0.4])
S_TEA = ([58.07, 72.08, 86.10], [0.4, 1.0, 0.7])


def key(struct) -> str:
    return metric_key(struct[0])


def lib_row(struct, peaks, adduct="[M+H]+", src="gnps", inst="Orbitrap", ce=(20.0,), pmz=None):
    smiles, formula = struct
    pmz = chem.ion_mz(chem.formula_mass(formula), adduct) if pmz is None else pmz
    return dict(ingest_lib=src, normalized_smiles=smiles, inchikey14="STOREDKEYIGNORED", molecular_formula=formula,
                ionization_mode="positive" if adduct.endswith("+") else "negative", instrument_type=inst,
                adduct=adduct, precursor_mz=pmz, ms2_mzs=np.asarray(peaks[0], dtype=float),
                ms2_normalized_intensities=np.asarray(peaks[1], dtype=float),
                collision_energy_ev=None if ce is None else np.asarray(ce, dtype=float))


def query_row(mid, sid, peaks, pmz, adduct="[M+H]+", ce=(20.0,), mode="auto"):
    if mode == "auto":
        mode = "positive" if adduct.endswith("+") else "negative"
    return dict(molecule_id=mid, spectrum_id=sid, ms2_mzs=np.asarray(peaks[0], dtype=float),
                ms2_normalized_intensities=np.asarray(peaks[1], dtype=float), base_peak_intensity=1e5,
                adduct=adduct, ionization_mode=mode, instrument_type="timsTOF", precursor_mz=pmz,
                collision_energy_orig="20", collision_energy_ev=None if ce is None else np.asarray(ce, dtype=float),
                collision_energy_orig_units="eV")


def mh(struct) -> float:
    return chem.ion_mz(chem.formula_mass(struct[1]), "[M+H]+")


def base_library_rows():
    return [lib_row(SAL, S_SAL), lib_row(SAL, S_SAL, src="riken", inst="LC-ESI-QTOF", ce=(40.0,)),
            lib_row(HB3, S_HB3), lib_row(HB4, S_HB4), lib_row(MSAL, S_MSAL),
            lib_row(TEA, S_TEA, src="enveda-180", inst="timsTOF")]


def pairs_for(mid, structs_) -> pd.DataFrame:
    return pd.DataFrame([dict(molecule_id=mid, cand_key=key(s), smiles=s[0]) for s in structs_])

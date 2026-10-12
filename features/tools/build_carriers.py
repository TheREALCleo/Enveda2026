"""Build the carrier / control set used to validate rare chemistry on real training spectra.

    python -m features.tools.build_carriers                 # every stage (about 10 minutes, one process)
    python -m features.tools.build_carriers --stage census  # one stage: light, counts, census, select, spectra, qc
    python -m features.tools.build_carriers --check         # recompute the selection and compare with the cache

The 400-molecule sample holds no or almost no carrier of several chemistries (sulfate, phosphate,
N-acetylhexosamine, malonyl, glucuronide, ...). This tool is the one sanctioned exception to "work
on the sample": it counts F3's substructures in ALL 275,810 training structures and then makes a
single bounded pass over train.parquet (column projection, selected rows only) to pull the spectra
of carriers and of random controls. Everything goes to data/fe_sample/cache_loose/ (git-ignored,
derived competition data: never commit). VALIDATION ONLY: it reads labels; no feature code imports it.

Stages
  light    ingest_lib, inchikey14, adduct, instrument_type, ionization_mode of every row
  counts   features.f3_cs substructure counts of every structure, plus looser yardstick patterns
           (prefix L_) used only to look for carriers the F3 SMARTS miss, and element counts
  census   per structure: spectra per instrument class (test adducts only). Also writes
           features/f3_cs/validation_census.csv and features/f3_cs/measured_census.py
  select   pseudo-molecules: per instrument class N_CONTROL random controls, every natural-product
           timsTOF structure, and up to CAP carriers of each group
  spectra  their spectra in the test.parquet schema (one pass over the 21 row groups)
  qc       features.f2_qc.compute.compute_all on those spectra

A pseudo-molecule is one training structure seen through ONE source library and ONE instrument
class, test adducts only, formula mass in the hidden-test range, at most 16 spectra, as
features.tools.build_sample makes them. Source library per structure and class: one with
negative-mode rows first, then the most rows. Instrument classes: 'tims' = timsTOF (the hidden
test's instrument), 'hr' = every other high-resolution analyser (Orbitrap, FT, QTOF, TOF);
unit-resolution and unlabelled rows are left out. Seed 20261010.

Sizes of the run of 2026-10-09: 179,938 timsTOF and 88,318 other high-resolution structures in
range; 6,721 pseudo-molecules and 42,169 spectra selected (timsTOF 2,182 / 10,107, other 4,539 /
32,062), 223 of them structures of the 400 sample queries (flag in_sample).
"""
from __future__ import annotations

import hashlib
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features.common import chem, sample
from features.common.paths import SAMPLE_DIR, raw_dir

SEED = 20261010
OUT = SAMPLE_DIR / "cache_loose"
F3_DIR = Path(__file__).resolve().parents[1] / "f3_cs"
MAX_SPECTRA = 16
MASS_RANGE = (157.0, 1159.0)            # hidden-test mass range used by features.tools.build_sample
N_CONTROL = {"tims": 1200, "hr": 1200}
CAP = {"named": 150, "other": 50, "loose": 100}
NAMED = ["sulfate", "phosphate", "hexnac", "malonyl_ester", "glucuronide", "pentoside", "pentoside_n",
         "hexoside_c", "feruloyl_ester", "caffeoyl_ester", "coumaroyl_ester", "galloyl_ester", "quinic_acid",
         "tropane", "phosphocholine", "n_trimethyl", "prenyl", "tigloyl_ester", "deoxyhexoside", "hexoside_o"]
OTHER = ["methyl_ester", "acetyl_ester", "n_acetyl", "n_quaternary", "nitro", "aldehyde", "thiol", "iodo",
         "methylenedioxy", "n_dimethyl", "s_methyl", "guanidine", "hydroxybenzyl", "methoxybenzyl", "flav_a57",
         "thiq", "adenine", "guanine", "benzoyl", "catechol"]
LOOSE_GROUPS = ["L_sulfate", "L_feruloyl", "L_caffeoyl", "L_coumaroyl", "L_galloyl", "L_tropane", "L_hexoside_c",
                "L_glucuronide", "L_malonyl"]
TEST_COLUMNS = ["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity",
                "adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_orig",
                "collision_energy_ev", "collision_energy_orig_units"]
HR = re.compile(r"tof|orbitrap|qft|itft|-ft$|esi-ft|hybrid ft|maxis|exactive|qehf|impact|hrms|synapt")

# Looser yardsticks than F3's definitions: supersets on purpose (acids and amides as well as esters,
# nortropanes, any carbon at a C-glycosidic anomeric centre). Never used by a feature.
LOOSE = {
    "L_sulfate": "[#16](~[#8])(~[#8])(~[#8])~[#8]",
    "L_s_o3": "[#16](~[#8])(~[#8])~[#8]",
    "L_phosphate": "[#15](~[#8])(~[#8])(~[#8])~[#8]",
    "L_p_any": "[#15]",
    "L_hexnac": "[CH3][CX3](=[OX1])[NX3][CX4;R]1[CX4;R]([#8,#7])[OX2;R][CX4;R][CX4;R][CX4;R]1",
    "L_nacetyl_sugar": "[CH3][CX3](=[OX1])[NX3][CX4;R][CX4;R]([#8,#7])[OX2;R]",
    "L_malonyl": "[OX2][CX3](=[OX1])[CH2][CX3](=[OX1])[OX2,OX1-]",
    "L_feruloyl": "[CX3](=[OX1])[CH1]=[CH1]c1ccc([OX2])c([OX2][CH3])c1",
    "L_caffeoyl": "[CX3](=[OX1])[CH1]=[CH1]c1ccc([OX2H1])c([OX2H1])c1",
    "L_coumaroyl": "[CX3](=[OX1])[CH1]=[CH1]c1ccc([OX2H1])cc1",
    "L_galloyl": "[CX3](=[OX1])c1cc([OX2H1])c([OX2H1])c([OX2H1])c1",
    "L_phosphocholine": "[CH3][N+]([CH3])([CH3])[CH2][CH2][OX2][#15]",
    "L_choline": "[CH3][N+]([CH3])([CH3])[CH2][CH2][OX2]",
    "L_tigloyl": "[CX3](=[OX1])([OX2])[CX3]([CH3])=[CH1][CH3]",
    "L_senecioyl": "[CX3](=[OX1])([OX2])[CH1]=[CX3]([CH3])[CH3]",
    "L_glucuronide": "[CX4;R]1([#8,#7])[OX2;R][CX4;R]([CX3](=[OX1])[OX2,OX1-])[CX4;R]([#8])[CX4;R]([#8])[CX4;R]1[#8]",
    "L_hexoside_c": "[#6;!$([#6]=O)][CX4H1;R;!$(C([OX2])[OX2])]1[OX2;R][CX4;R]([CX4H2][OX2])[CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]1[OX2]",
    "L_pentopyranoside": "[OX2;!$([OH])]([#6])[CX4;R]1[OX2;R][CX4H2;R][CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]1[OX2]",
    "L_pentofuranoside": "[OX2;!$([OH])]([#6])[CX4;R]1[OX2;R][CX4;R]([CX4H2][OX2])[CX4;R]([OX2])[CX4;R]1[OX2]",
    "L_quinic": "[OX2]C1CC([OX2])(CC([OX2])C1[OX2])C(=O)[OX2,OX1-]",
    "L_tropane": "C1CC2CCC(C1)N2",
    "L_prenyl": "[CH3]C([CH3])=[CH1][CH2]",
    "L_n_trimethyl": "[CH3][NX4+]([CH3])[CH3]",
    "L_hexoside_o": "[OX2;!$([OH])]([#6])[CX4;R1]1[OX2;R1][CX4;R1]([CX4H2][OX2])[CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1]1[OX2]",
    "L_deoxyhexoside": "[OX2;!$([OH])]([#6])[CX4;R1]1[OX2;R1][CX4;R1]([CH3])[CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1]1[OX2]",
    "L_steroid": "C1CCC2C(C1)CCC1C2CCC2CCCC12",
}
# F3 id -> the looser yardstick it is compared with in validation_census.csv
YARDSTICK = {"sulfate": "L_sulfate", "phosphate": "L_phosphate", "hexnac": "L_hexnac", "malonyl_ester": "L_malonyl",
             "feruloyl_ester": "L_feruloyl", "caffeoyl_ester": "L_caffeoyl", "coumaroyl_ester": "L_coumaroyl",
             "galloyl_ester": "L_galloyl", "phosphocholine": "L_phosphocholine", "glucuronide": "L_glucuronide",
             "hexoside_c": "L_hexoside_c", "quinic_acid": "L_quinic", "tropane": "L_tropane", "prenyl": "L_prenyl",
             "n_trimethyl": "L_n_trimethyl", "hexoside_o": "L_hexoside_o", "deoxyhexoside": "L_deoxyhexoside"}


def _instrument_class(instrument_type: pd.Series) -> np.ndarray:
    inst = instrument_type.astype(object).fillna("").str.lower()
    return np.where(inst.eq("timstof"), "tims", np.where(inst.map(lambda s: bool(HR.search(s))), "hr", "other"))


def stage_light():
    import pyarrow.parquet as pq
    cols = ["ingest_lib", "inchikey14", "adduct", "instrument_type", "ionization_mode"]
    light = pq.read_table(raw_dir() / "train.parquet", columns=cols, read_dictionary=cols).to_pandas()
    light["row_id"] = np.arange(len(light), dtype=np.int64)
    OUT.mkdir(parents=True, exist_ok=True)
    light.to_parquet(OUT / "light.parquet", index=False)
    print(f"light: {len(light):,} rows, {light.inchikey14.nunique():,} structures")


def stage_counts():
    from rdkit import Chem, RDLogger
    from features.f3_cs import compute as cs
    RDLogger.DisableLog("rdApp.*")
    st = sample.load_structures()
    patt = {k: Chem.MolFromSmarts(v) for k, v in LOOSE.items()}
    names = [f"cs_n_{sid}" for sid in cs.SUBSTRUCTURE_DEFS]
    cols = names + list(LOOSE) + ["el_S", "el_P", "el_N", "el_Cl", "el_Br", "el_F", "el_I", "el_O", "el_C", "charge"]
    out = np.full((len(st), len(cols)), -1, dtype=np.int16)
    t0 = time.time()
    for i, smi in enumerate(st.normalized_smiles.tolist()):
        mol = cs.parse(smi)
        if mol is None:
            continue
        c = cs.substructure_counts(mol)
        row = [c[n] for n in names]
        row += [len(mol.GetSubstructMatches(patt[k], maxMatches=200)) for k in LOOSE]
        comp = cs.composition(mol)
        row += [comp.get(e, 0) for e in ("S", "P", "N", "Cl", "Br", "F", "I", "O", "C")]
        row.append(Chem.GetFormalCharge(mol))
        out[i] = np.clip(row, -30000, 30000)
    tab = pd.DataFrame(out, columns=cols, index=pd.Index(st.inchikey14.to_numpy(), name="inchikey14"))
    tab.to_parquet(OUT / "struct_counts.parquet")
    print(f"counts: {len(tab):,} structures, {int((tab.iloc[:, 0] < 0).sum())} unparseable, {time.time() - t0:.0f}s")


def stage_census():
    light = pd.read_parquet(OUT / "light.parquet")
    counts = pd.read_parquet(OUT / "struct_counts.parquet")
    light["cls"] = _instrument_class(light.instrument_type)
    ok = light[light.adduct.astype(object).isin(chem.TEST_ADDUCTS)]
    per = (ok.groupby(["inchikey14", "cls"], observed=True).size().unstack(fill_value=0)
           .reindex(columns=["tims", "hr", "other"], fill_value=0))
    per.columns = ["n_tims", "n_hr", "n_other"]
    neg = ok[ok.ionization_mode.astype(object).eq("negative")]
    pern = (neg.groupby(["inchikey14", "cls"], observed=True).size().unstack(fill_value=0)
            .reindex(columns=["tims", "hr"], fill_value=0))
    pern.columns = ["n_tims_neg", "n_hr_neg"]
    libs = ok[ok.cls == "tims"].groupby("inchikey14", observed=True).ingest_lib.agg(
        lambda s: "|".join(sorted(set(s.astype(str)))))
    st = counts.join(per, how="left").join(pern, how="left").fillna(
        {"n_tims": 0, "n_hr": 0, "n_other": 0, "n_tims_neg": 0, "n_hr_neg": 0})
    st["tims_libs"] = libs.astype(object).reindex(st.index).astype(object).where(lambda s: s.notna(), "")
    st.to_parquet(OUT / "struct_census.parquet")

    has_t, has_h = st.n_tims > 0, st.n_hr > 0
    np_t = st.tims_libs.str.contains("np-examples")
    rows = []
    for col in [c for c in st.columns if c.startswith("cs_n_")]:
        sid = col[len("cs_n_"):]
        car = st[col] > 0
        row = dict(substructure=sid, carriers=int(car.sum()), share=round(float(car.mean()), 6),
                   with_timstof_spectra=int((car & has_t).sum()), of_which_np_examples=int((car & np_t).sum()),
                   with_timstof_negative=int((car & (st.n_tims_neg > 0)).sum()),
                   with_other_hr_spectra=int((car & has_h).sum()), with_other_hr_negative=int((car & (st.n_hr_neg > 0)).sum()),
                   max_count=int(st[col].max()))
        y = YARDSTICK.get(sid)
        if y:
            loose = st[y] > 0
            row.update(yardstick=y, yardstick_carriers=int(loose.sum()), yardstick_only=int((loose & ~car).sum()),
                       f3_only=int((car & ~loose).sum()))
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(F3_DIR / "validation_census.csv", index=False)
    lines = ['"""Generated by features.tools.build_carriers (stage census). Do not edit.',
             "",
             "Per substructure id: carriers among all training structures (n), those with timsTOF spectra of a test",
             "adduct (tims; np = of which enveda-np-examples) and those with such spectra on another high-resolution",
             f"instrument (hr). {len(st):,} structures, {int(has_t.sum()):,} with timsTOF spectra ({int(np_t.sum())} natural-product",
             f"examples), {int(has_h.sum()):,} with other high-resolution spectra. validation_census.csv has the full table.",
             '"""',
             "CENSUS = {"]
    for r in t.itertuples():
        lines.append(f"    {r.substructure!r}: dict(n={r.carriers}, tims={r.with_timstof_spectra}, "
                     f"np={r.of_which_np_examples}, hr={r.with_other_hr_spectra}),")
    lines.append("}")
    (F3_DIR / "measured_census.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"census: {len(st):,} structures; timsTOF {int(has_t.sum()):,} ({int(np_t.sum())} np-examples); "
          f"other high-resolution {int(has_h.sum()):,}; both {int((has_t & has_h).sum()):,}")


def select():
    """(molecules frame, {row_id: molecule_id}) of the selection; deterministic for SEED."""
    rng = np.random.default_rng(SEED)
    light = pd.read_parquet(OUT / "light.parquet")
    for c in ("ingest_lib", "inchikey14", "adduct", "instrument_type", "ionization_mode"):
        light[c] = light[c].astype(object)
    light["cls"] = _instrument_class(light.instrument_type)
    light = light[light.adduct.isin(chem.TEST_ADDUCTS) & light.cls.isin(["tims", "hr"])]
    counts = pd.read_parquet(OUT / "struct_counts.parquet")
    st = sample.load_structures().set_index("inchikey14")
    in_range = st.mono_mass.between(*MASS_RANGE)
    light = light[light.inchikey14.map(in_range).fillna(False).astype(bool)]
    sample_keys = set(sample.load_labels().inchikey14)

    light["is_neg"] = light.ionization_mode.eq("negative")
    g = light.groupby(["cls", "inchikey14", "ingest_lib"]).agg(n=("row_id", "size"), n_neg=("is_neg", "sum")).reset_index()
    g["has_neg"] = g.n_neg > 0
    g = g.sort_values(["cls", "inchikey14", "has_neg", "n", "ingest_lib"], ascending=[True, True, False, False, True])
    best = g.drop_duplicates(["cls", "inchikey14"], keep="first").set_index(["cls", "inchikey14"])

    chosen: dict = {}
    for cls in ("tims", "hr"):
        sub = best.loc[cls]
        pop = np.sort(sub.index.to_numpy())
        popset = set(pop)
        for k in rng.choice(pop, size=min(N_CONTROL[cls], len(pop)), replace=False):
            chosen.setdefault((cls, k), set()).add("control")
        if cls == "tims":       # every natural-product timsTOF structure: the only timsTOF carriers of most groups
            for k in sub[sub.ingest_lib.eq("enveda-np-examples")].index:
                chosen.setdefault((cls, k), set()).add("np_all")
        for kind, ids in (("named", NAMED), ("other", OTHER), ("loose", LOOSE_GROUPS)):
            for sid in ids:
                col = sid if sid.startswith("L_") else f"cs_n_{sid}"
                car = np.sort(np.array([k for k in counts.index[counts[col].to_numpy() > 0] if k in popset], dtype=object))
                take = car if len(car) <= CAP[kind] else rng.choice(car, size=CAP[kind], replace=False)
                for k in take:
                    chosen.setdefault((cls, k), set()).add(col)

    mols, rows_of = [], {}
    by = {k: v.row_id.to_numpy() for k, v in light.groupby(["cls", "inchikey14", "ingest_lib"])}
    for (cls, key), why in sorted(chosen.items()):
        lib = best.loc[(cls, key), "ingest_lib"]
        rows = by[(cls, key, lib)]
        if len(rows) > MAX_SPECTRA:
            rows = np.sort(rng.choice(rows, size=MAX_SPECTRA, replace=False))
        mid = "v_" + hashlib.sha1(f"{SEED}|{cls}|{lib}|{key}".encode()).hexdigest()[:10]
        for r in rows:
            rows_of[int(r)] = mid
        mols.append(dict(molecule_id=mid, inchikey14=key, cls=cls, ingest_lib=lib, n_spectra=len(rows),
                         is_control="control" in why, in_sample=key in sample_keys, why="|".join(sorted(why))))
    mols = pd.DataFrame(mols).merge(st[["normalized_smiles", "molecular_formula", "mono_mass"]],
                                    left_on="inchikey14", right_index=True, how="left")
    return mols, rows_of


def stage_select():
    mols, rows_of = select()
    mols.to_parquet(OUT / "carrier_molecules.parquet", index=False)
    pd.Series(rows_of, name="molecule_id").rename_axis("row_id").reset_index().to_parquet(OUT / "carrier_rows.parquet", index=False)
    print(mols.groupby("cls").agg(molecules=("molecule_id", "size"), spectra=("n_spectra", "sum"),
                                  controls=("is_control", "sum"), in_sample=("in_sample", "sum")).to_string())


def stage_spectra():
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = pd.read_parquet(OUT / "carrier_rows.parquet")
    rows_of = dict(zip(rows.row_id.astype(int), rows.molecule_id))
    cols = [c for c in TEST_COLUMNS if c not in ("molecule_id", "spectrum_id")]
    pf = pq.ParquetFile(raw_dir() / "train.parquet")
    idx = np.array(sorted(rows_of), dtype=np.int64)
    parts, offset = [], 0
    for rg in range(pf.metadata.num_row_groups):        # one pass, projected columns, selected rows only
        n = pf.metadata.row_group(rg).num_rows
        local = idx[(idx >= offset) & (idx < offset + n)] - offset
        if len(local):
            tbl = pf.read_row_group(rg, columns=cols).take(pa.array(local))
            parts.append(tbl.append_column("row_id", pa.array(local + offset)))
        offset += n
    q = pa.concat_tables(parts).to_pandas()
    q["molecule_id"] = q.row_id.map(rows_of)
    q = q.sort_values(["molecule_id", "row_id"]).reset_index(drop=True)
    q["spectrum_id"] = [f"vs_{i:06d}" for i in range(len(q))]
    q[TEST_COLUMNS + ["row_id"]].to_parquet(OUT / "carrier_queries.parquet", index=False)
    print(f"spectra: {len(q):,} rows for {q.molecule_id.nunique():,} pseudo-molecules")


def stage_qc(tol=chem.DEFAULT_TOL, tag="base"):
    from features.f2_qc.compute import compute_all
    q = pd.read_parquet(OUT / "carrier_queries.parquet")
    t0 = time.time()
    feats = compute_all(q, tol)
    feats.to_parquet(OUT / f"carrier_qc_{tag}.parquet")
    print(f"qc: {feats.shape[0]:,} molecules x {feats.shape[1]} columns in {time.time() - t0:.0f}s ({tol})")


def check() -> bool:
    """Does the selection recomputed from the caches equal the cached one?"""
    mols, rows_of = select()
    old = pd.read_parquet(OUT / "carrier_molecules.parquet")
    same_mols = set(mols.molecule_id) == set(old.molecule_id) and len(mols) == len(old)
    q = pd.read_parquet(OUT / "carrier_queries.parquet", columns=["row_id", "molecule_id"])
    same_rows = dict(zip(q.row_id.astype(int), q.molecule_id)) == rows_of
    print(f"selection: {len(mols):,} pseudo-molecules, {len(rows_of):,} spectra; "
          f"molecules identical to the cache: {same_mols}; spectra rows identical: {same_rows}")
    return same_mols and same_rows


STAGES = {"light": stage_light, "counts": stage_counts, "census": stage_census, "select": stage_select,
          "spectra": stage_spectra, "qc": stage_qc}


def main(argv):
    if "--check" in argv:
        return 0 if check() else 1
    wanted = list(STAGES)
    if "--stage" in argv:
        wanted = argv[argv.index("--stage") + 1].split(",")
    for name in wanted:
        STAGES[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

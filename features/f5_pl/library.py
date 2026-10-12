"""The reference library as flat numpy arrays.

Rows are training spectra sorted by structure; structures are identified by the
official metric key, never the stored inchikey14. Nothing is removed for a
query at build time: exclusion is a boolean row mask made per molecule by
`Library.visible`, so class-1-style and class-2-style runs share one object.

Build once (a few seconds per 100k rows plus about 10 ms per structure for the
metric key), save with `Library.save`, reload with `Library.load`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from features.common import chem
from features.f5_pl import similarity as sim
from features.f5_pl import structs

BIN_DA = 0.01               # width of the m/z bins used for open search and count tables
MAX_BIN_MZ = 2000.0
TE_MIN_REL = 0.05           # a row "shows" a bin when a fragment peak there is >= 5 % of its largest fragment
PRECURSOR_OK_PPM = 20.0     # |precursor - (structure + adduct)| above this marks a row as mass-inconsistent

INST_UNKNOWN, INST_TIMS, INST_FT, INST_QTOF, INST_LOW = 0, 1, 2, 3, 4
_CHARGE_TAIL = re.compile(r"[+-]\d*$")

LIB_COLUMNS = ["ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula", "ionization_mode",
               "instrument_type", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
               "collision_energy_ev"]


def instrument_family(name) -> int:
    """Coarse analyser family from the free-text instrument string.

    Only two distinctions are used downstream: timsTOF against everything else,
    and unit-resolution analysers (triple quadrupole, ion trap), whose peaks
    cannot be matched at 0.01 Da and are left out of peak matching. Measured on
    the sample: 14.9 % of their nearest peaks to a true-structure query lie
    within 10 mDa, against 90 to 94 % for Orbitrap and QTOF rows.
    """
    s = (name or "").strip().lower() if isinstance(name, str) else ""
    if not s or s in ("nan", "n/a", "none"):
        return INST_UNKNOWN
    if "timstof" in s or "tims" in s:
        return INST_TIMS
    if any(t in s for t in ("orbitrap", "qft", "itft", "-ft", "hybrid ft", "exactive", "qehf", "hrms", "fticr")):
        return INST_FT
    if any(t in s for t in ("tof", "impact", "maxis")):
        return INST_QTOF
    if any(t in s for t in ("qq", "ion trap", "iontrap", "qit", "quattro", "triple", "ebeb")) \
            or s in ("lit", "lc-esi-it", "lc-esi-q", "gc-ei-q", "esi-it"):
        return INST_LOW
    return INST_UNKNOWN


def polarity_code(mode, adduct=None) -> int:
    """+1, -1, or 0 when neither the mode string nor the adduct's sign decides."""
    s = mode.strip().lower() if isinstance(mode, str) else ""
    if s.startswith("pos"):
        return 1
    if s.startswith("neg"):
        return -1
    if isinstance(adduct, str) and adduct.strip()[-1:] in "+-" and adduct.strip():
        return 1 if adduct.strip().endswith("+") else -1
    return 0


def formula_mass_safe(formula) -> float:
    """Monoisotopic mass of a formula string; a trailing charge mark ('C15H11O5+') is ignored."""
    if not isinstance(formula, str) or not formula:
        return np.nan
    try:
        return chem.formula_mass(_CHARGE_TAIL.sub("", formula.strip()))
    except ValueError:
        return np.nan


def ce_summary(ce) -> tuple[float, int]:
    """(mean collision energy in eV or nan, number of energies in the list)."""
    if ce is None:
        return np.nan, 0
    try:
        arr = np.atleast_1d(np.asarray(ce, dtype=np.float64))
    except (TypeError, ValueError):
        return np.nan, 0
    arr = arr[np.isfinite(arr)]
    return (float(arr.mean()), int(arr.size)) if arr.size else (np.nan, 0)


def ce_list(ce) -> tuple:
    """Finite collision energies rounded to 0.1 eV, sorted."""
    if ce is None:
        return ()
    try:
        arr = np.atleast_1d(np.asarray(ce, dtype=np.float64))
    except (TypeError, ValueError):
        return ()
    return tuple(sorted(round(float(x), 1) for x in arr[np.isfinite(arr)]))


def redundant_merged(groups, energies) -> np.ndarray:
    """True for a merged spectrum (>= 2 energies) whose every energy is also the energy of a
    single-energy spectrum in the same group (F1's 'redundant merged'). Groups are hashable labels."""
    singles: dict = {}
    for g, e in zip(groups, energies):
        if len(e) == 1:
            singles.setdefault(g, set()).add(e[0])
    return np.array([len(e) >= 2 and all(x in singles.get(g, ()) for x in e) for g, e in zip(groups, energies)],
                    dtype=bool)


def _iter_rows(source):
    """Yield dict rows (LIB_COLUMNS) from a parquet path, a pyarrow Table or a pandas DataFrame."""
    import pandas as pd
    if isinstance(source, pd.DataFrame):
        cols = [c for c in LIB_COLUMNS if c in source.columns]
        for rec in source[cols].to_dict("records"):
            yield rec
        return
    import pyarrow as pa
    import pyarrow.parquet as pq
    if isinstance(source, pa.Table):
        batches = source.select([c for c in LIB_COLUMNS if c in source.column_names]).to_batches(max_chunksize=8192)
    else:
        pf = pq.ParquetFile(str(source))
        names = [c for c in LIB_COLUMNS if c in pf.schema_arrow.names]
        batches = pf.iter_batches(batch_size=8192, columns=names)
    for batch in batches:
        n = batch.num_rows
        cols = {}
        for name in batch.schema.names:
            arr = batch.column(name)
            if pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type):
                off = arr.offsets.to_numpy()
                vals = arr.values.to_numpy(zero_copy_only=False)
                null = arr.is_null().to_numpy(zero_copy_only=False)
                cols[name] = [None if null[i] else vals[off[i]:off[i + 1]] for i in range(n)]
            else:
                cols[name] = arr.to_pylist()
        for i in range(n):
            yield {k: v[i] for k, v in cols.items()}


@dataclass
class Library:
    # --- rows, sorted by structure
    row_struct: np.ndarray      # int32, index into the structure arrays
    row_pol: np.ndarray         # int8, +1 / -1 / 0
    row_adduct: np.ndarray      # int16, index into `adducts`
    row_nmol: np.ndarray        # int8, molecules in the ion (2 for a dimer; 0 = adduct not parseable)
    row_src: np.ndarray         # int16, index into `sources`
    row_inst: np.ndarray        # int8, instrument family
    row_pmz: np.ndarray         # float64
    row_ce: np.ndarray          # float32, mean eV or nan
    row_ce_n: np.ndarray        # int8, number of merged energies
    row_mass_ok: np.ndarray     # bool, precursor agrees with structure + adduct within PRECURSOR_OK_PPM
    row_redundant: np.ndarray   # bool, energy-merged row whose every energy also exists as a single-energy
                                # row of the same structure, source and adduct (it is the sum of those rows)
    pk_ptr: np.ndarray          # int64 [n_rows + 1]
    pk_mz: np.ndarray           # float64
    pk_it: np.ndarray           # float32, largest fragment = 1
    pk_w: np.ndarray            # float32, entropy-weighted intensity
    pk_rank: np.ndarray         # int16, intensity rank inside the row
    adducts: np.ndarray         # str
    sources: np.ndarray         # str
    # --- structures
    struct_key: np.ndarray      # str, metric key
    struct_smiles: np.ndarray   # str
    struct_mass: np.ndarray     # float64, neutral monoisotopic
    struct_ptr: np.ndarray      # int64 [n_struct + 1], row range of each structure
    struct_ok: np.ndarray       # bool, RDKit could describe it
    struct_morgan: np.ndarray   # uint8 [n_struct, 256]
    struct_morgan1: np.ndarray  # uint8 [n_struct, 128]
    struct_maccs: np.ndarray    # uint8 [n_struct, 21]
    struct_elements: np.ndarray  # int16 [n_struct, 16]
    struct_scaffold: np.ndarray  # int64, hash of the generic Murcko scaffold (0 = acyclic / unknown)
    match_da: float = sim.MATCH_DA
    _cache: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ basics
    @property
    def n_rows(self) -> int:
        return int(self.row_struct.size)

    @property
    def n_struct(self) -> int:
        return int(self.struct_key.size)

    @property
    def key_to_struct(self) -> dict:
        if "k2s" not in self._cache:
            self._cache["k2s"] = {k: i for i, k in enumerate(self.struct_key.tolist())}
        return self._cache["k2s"]

    @property
    def source_index(self) -> dict:
        if "src" not in self._cache:
            self._cache["src"] = {k: i for i, k in enumerate(self.sources.tolist())}
        return self._cache["src"]

    @property
    def adduct_index(self) -> dict:
        if "add" not in self._cache:
            self._cache["add"] = {k: i for i, k in enumerate(self.adducts.tolist())}
        return self._cache["add"]

    @property
    def row_nfrag(self) -> np.ndarray:
        if "nfrag" not in self._cache:
            self._cache["nfrag"] = np.diff(self.pk_ptr)
        return self._cache["nfrag"]

    @property
    def struct_formula_id(self) -> np.ndarray:
        if "fid" not in self._cache:
            self._cache["fid"] = structs.formula_id(self.struct_elements)
        return self._cache["fid"]

    @property
    def mass_order(self):
        if "mord" not in self._cache:
            order = np.argsort(self.struct_mass, kind="stable")
            self._cache["mord"] = (order, self.struct_mass[order])
        return self._cache["mord"]

    def structs_in_window(self, mass: float, ppm: float) -> np.ndarray:
        """Structure indices whose neutral mass is within ppm of `mass`."""
        if not np.isfinite(mass):
            return np.zeros(0, np.int64)
        order, sorted_mass = self.mass_order
        lo, hi = np.searchsorted(sorted_mass, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
        return np.sort(order[lo:hi])

    def rows_of(self, struct_idx: np.ndarray) -> np.ndarray:
        """Row indices of the given structures, ascending."""
        struct_idx = np.asarray(struct_idx, dtype=np.int64)
        if struct_idx.size == 0:
            return np.zeros(0, np.int64)
        starts, ends = self.struct_ptr[struct_idx], self.struct_ptr[struct_idx + 1]
        return gather_index(starts, ends - starts)

    def visible(self, exclude) -> np.ndarray:
        """Row mask for one molecule. `exclude` holds metric keys (every row of that
        structure is hidden) and/or (metric key, ingest_lib) tuples (only that source)."""
        vis = np.ones(self.n_rows, dtype=bool)
        for item in exclude or ():
            if isinstance(item, (tuple, list)):
                key, src = item[0], item[1]
            else:
                key, src = item, None
            s = self.key_to_struct.get(key)
            if s is None:
                continue
            lo, hi = self.struct_ptr[s], self.struct_ptr[s + 1]
            if src is None:
                vis[lo:hi] = False
            else:
                code = self.source_index.get(src)
                if code is not None:
                    vis[lo:hi] &= self.row_src[lo:hi] != code
        return vis

    def block(self, rows: np.ndarray, pmz=None) -> sim.Block:
        """Peaks of the given rows as a similarity Block (owner = position in `rows`)."""
        rows = np.asarray(rows, dtype=np.int64)
        starts, lens = self.pk_ptr[rows], self.pk_ptr[rows + 1] - self.pk_ptr[rows]
        idx = gather_index(starts, lens)
        owner = np.repeat(np.arange(rows.size, dtype=np.int64), lens)
        return sim.Block(rows.size, owner, self.pk_mz[idx], self.pk_it[idx].astype(np.float64),
                         self.pk_w[idx].astype(np.float64), self.pk_rank[idx],
                         self.row_pmz[rows] if pmz is None else np.asarray(pmz, dtype=np.float64))

    def row_peaks(self, r: int):
        lo, hi = self.pk_ptr[r], self.pk_ptr[r + 1]
        return self.pk_mz[lo:hi], self.pk_it[lo:hi].astype(np.float64)

    # ------------------------------------------------------- binned matrices
    def binned(self, pol: int) -> dict:
        """Sparse matrices over the rows of one polarity (built on first use).

        rows   global row indices, ascending (so still grouped by structure)
        LT     CSR [bins, rows]: sqrt intensity / sqrt(sum intensity), by fragment m/z bin
        LNT    CSR [bins, rows]: the same by neutral-loss bin (precursor - m/z)
        TF, TN CSC [rows, bins] binary: row shows a fragment / loss bin at >= TE_MIN_REL
        srow   first position in `rows` of each structure present; sidx their structure indices
        inv    for each row, the position of its structure in sidx
        """
        key = ("bin", pol)
        if key in self._cache:
            return self._cache[key]
        rows = np.flatnonzero((self.row_pol == pol) & (self.row_inst != INST_LOW) & (self.row_nfrag > 0))
        n = rows.size
        nb = int(MAX_BIN_MZ / BIN_DA)
        if n == 0:
            empty = sp.csr_matrix((nb, 0), dtype=np.float32)
            out = dict(rows=rows, LT=empty, LNT=empty, TF=sp.csc_matrix((0, nb), dtype=np.float32),
                       TN=sp.csc_matrix((0, nb), dtype=np.float32), srow=np.zeros(0, np.int64),
                       sidx=np.zeros(0, np.int64), inv=np.zeros(0, np.int64))
            self._cache[key] = out
            return out
        starts, lens = self.pk_ptr[rows], self.pk_ptr[rows + 1] - self.pk_ptr[rows]
        idx = gather_index(starts, lens)
        owner = np.repeat(np.arange(n, dtype=np.int64), lens)
        mz, it = self.pk_mz[idx], self.pk_it[idx].astype(np.float64)
        val = np.sqrt(it / np.bincount(owner, it, n)[owner]).astype(np.float32)
        b = np.floor(mz / BIN_DA).astype(np.int64)
        ok = (b >= 0) & (b < nb)
        LT = sp.csr_matrix((val[ok], (b[ok], owner[ok])), shape=(nb, n))
        nl = self.row_pmz[rows][owner] - mz
        bn = np.floor(nl / BIN_DA).astype(np.int64)
        okn = np.isfinite(nl) & (bn >= 0) & (bn < nb)
        LNT = sp.csr_matrix((val[okn], (bn[okn], owner[okn])), shape=(nb, n))
        strong = it >= TE_MIN_REL
        one = np.ones(int((ok & strong).sum()), np.float32)
        TF = sp.csc_matrix((one, (owner[ok & strong], b[ok & strong])), shape=(n, nb))
        one = np.ones(int((okn & strong).sum()), np.float32)
        TN = sp.csc_matrix((one, (owner[okn & strong], bn[okn & strong])), shape=(n, nb))
        rs = self.row_struct[rows]
        srow = np.flatnonzero(np.concatenate(([True], rs[1:] != rs[:-1])))
        inv = np.repeat(np.arange(srow.size, dtype=np.int64), np.diff(np.concatenate((srow, [n]))))
        out = dict(rows=rows, LT=LT, LNT=LNT, TF=TF, TN=TN, srow=srow, sidx=rs[srow].astype(np.int64), inv=inv)
        self._cache[key] = out
        return out

    def keys_matrix(self, vocab: str) -> np.ndarray:
        """float32 [n_struct, K] key matrix: 'maccs' (166 keys, bit 0 dropped) or 'morgan1' (1024 bits)."""
        key = ("keys", vocab)
        if key not in self._cache:
            if vocab == "maccs":
                self._cache[key] = structs.unpack(self.struct_maccs, structs.MACCS_BITS)[:, 1:]
            elif vocab == "morgan1":
                self._cache[key] = structs.unpack(self.struct_morgan1, structs.MORGAN_TE_BITS)
            else:
                raise ValueError(vocab)
        return self._cache[key]

    def keys_sparse(self, vocab: str) -> sp.csr_matrix:
        key = ("keys_sp", vocab)
        if key not in self._cache:
            self._cache[key] = sp.csr_matrix(self.keys_matrix(vocab))
        return self._cache[key]

    @property
    def morgan_sparse(self) -> sp.csr_matrix:
        """CSR [n_struct, 2048] of the Morgan radius-2 bits."""
        if "morgan_sp" not in self._cache:
            self._cache["morgan_sp"] = sp.csr_matrix(structs.unpack(self.struct_morgan, structs.MORGAN_BITS))
        return self._cache["morgan_sp"]

    @property
    def morgan_count(self) -> np.ndarray:
        if "morgan_n" not in self._cache:
            self._cache["morgan_n"] = np.asarray(self.morgan_sparse.sum(axis=1)).ravel()
        return self._cache["morgan_n"]

    # ------------------------------------------------------------- save / load
    _ARRAYS = ("row_struct", "row_pol", "row_adduct", "row_nmol", "row_src", "row_inst", "row_pmz", "row_ce",
               "row_ce_n", "row_mass_ok", "row_redundant", "pk_ptr", "pk_mz", "pk_it", "pk_w", "pk_rank", "adducts", "sources",
               "struct_key", "struct_smiles", "struct_mass", "struct_ptr", "struct_ok", "struct_morgan",
               "struct_morgan1", "struct_maccs", "struct_elements", "struct_scaffold")

    def save(self, path) -> None:
        np.savez(str(path), match_da=np.float64(self.match_da), **{k: getattr(self, k) for k in self._ARRAYS})

    @classmethod
    def load(cls, path) -> "Library":
        with np.load(str(path), allow_pickle=False) as z:
            return cls(**{k: z[k] for k in cls._ARRAYS}, match_da=float(z["match_da"]))


def gather_index(starts: np.ndarray, lens: np.ndarray) -> np.ndarray:
    """Concatenation of arange(s, s + l) for each (s, l), without a Python loop."""
    starts = np.asarray(starts, dtype=np.int64)
    lens = np.asarray(lens, dtype=np.int64)
    keep = lens > 0
    starts, lens = starts[keep], lens[keep]
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    step = np.ones(total, dtype=np.int64)
    step[0] = starts[0]
    pos = np.cumsum(lens)[:-1]
    step[pos] = starts[1:] - (starts[:-1] + lens[:-1]) + 1
    return np.cumsum(step)


def _metric_keys(smiles: list, n_proc: int) -> list:
    from features.common.paths import metric_key
    if n_proc and len(smiles) > 500:
        from multiprocessing import Pool
        with Pool(n_proc) as pool:
            return pool.map(metric_key, smiles, chunksize=64)
    return [metric_key(s) for s in smiles]


def build_library(source, n_proc: int = 0, key_cache: dict | None = None,
                  match_da: float = sim.MATCH_DA) -> Library:
    """Build a Library from training-schema rows (parquet path, pyarrow Table or DataFrame).

    key_cache maps a SMILES string to its metric key; missing ones are computed
    with paths.metric_key (RDKit 2026.03.3) and added to the dict in place.
    Rows whose structure has no SMILES are dropped: they cannot be keyed.
    """
    smiles_of, formula_of = [], []
    smi_index: dict = {}
    r_smi, r_pol, r_add, r_src, r_inst, r_pmz, r_ce, r_cen, r_cel = [], [], [], [], [], [], [], [], []
    mzs, its, ws, ranks, lens = [], [], [], [], []
    add_index: dict = {}
    src_index: dict = {}
    for rec in _iter_rows(source):
        smi = rec.get("normalized_smiles")
        if not isinstance(smi, str) or not smi:
            continue
        if smi not in smi_index:
            smi_index[smi] = len(smiles_of)
            smiles_of.append(smi)
            formula_of.append(rec.get("molecular_formula"))
        pmz = rec.get("precursor_mz")
        pmz = float(pmz) if pmz is not None else np.nan
        mz, it = sim.prep_peaks(rec.get("ms2_mzs"), rec.get("ms2_normalized_intensities"), pmz, match_da)
        adduct = rec.get("adduct") if isinstance(rec.get("adduct"), str) else ""
        src = rec.get("ingest_lib") if isinstance(rec.get("ingest_lib"), str) else ""
        ce, cen = ce_summary(rec.get("collision_energy_ev"))
        r_smi.append(smi_index[smi])
        r_pol.append(polarity_code(rec.get("ionization_mode"), adduct))
        r_add.append(add_index.setdefault(adduct, len(add_index)))
        r_src.append(src_index.setdefault(src, len(src_index)))
        r_inst.append(instrument_family(rec.get("instrument_type")))
        r_pmz.append(pmz)
        r_ce.append(ce)
        r_cen.append(min(cen, 127))
        r_cel.append(ce_list(rec.get("collision_energy_ev")))
        mzs.append(mz)
        its.append(it)
        ws.append(sim.entropy_weight(it))
        ranks.append(sim.intensity_rank(it))
        lens.append(mz.size)

    # --- structures by metric key
    key_cache = key_cache if key_cache is not None else {}
    todo = [s for s in smiles_of if s not in key_cache]
    for s, k in zip(todo, _metric_keys(todo, n_proc)):
        key_cache[s] = k
    smi_key = [key_cache[s] if key_cache[s] is not None else "UNKEYED:" + s for s in smiles_of]
    keys = sorted(set(smi_key))
    key_pos = {k: i for i, k in enumerate(keys)}
    smi_struct = np.array([key_pos[k] for k in smi_key], dtype=np.int64)
    n_struct = len(keys)
    rep = np.full(n_struct, -1, dtype=np.int64)          # first SMILES seen for each key
    for i in range(len(smiles_of) - 1, -1, -1):
        rep[smi_struct[i]] = i
    rep_smiles = [smiles_of[i] for i in rep]
    ok, morgan, morgan1, maccs, elements, scaffold = structs.describe_many(rep_smiles, n_proc)
    mass = np.array([formula_mass_safe(formula_of[i]) for i in rep], dtype=np.float64)
    el_mass = np.array([chem.MONO.get(e, np.nan) for e in structs.ELEMENTS[:-1]] + [np.nan])
    from_el = np.where(elements[:, -1] == 0, (elements[:, :-1] * el_mass[:-1]).sum(axis=1), np.nan)
    mass = np.where(np.isfinite(mass), mass, np.where(ok, from_el, np.nan))

    # --- rows sorted by structure
    n_rows = len(r_smi)
    row_struct = smi_struct[np.asarray(r_smi, dtype=np.int64)] if n_rows else np.zeros(0, np.int64)
    order = np.argsort(row_struct, kind="stable")
    lens_arr = np.asarray(lens, dtype=np.int64)[order]
    take = lambda seq, dtype: (np.asarray(seq, dtype=dtype)[order] if n_rows else np.zeros(0, dtype))
    cat = lambda parts, dtype: (np.concatenate([parts[i] for i in order]).astype(dtype) if n_rows and lens_arr.sum()
                                else np.zeros(0, dtype))
    adducts = np.array(sorted(add_index, key=add_index.get), dtype=str) if add_index else np.zeros(0, dtype=str)
    row_adduct = take(r_add, np.int16)
    row_pmz = take(r_pmz, np.float64)
    row_struct = row_struct[order].astype(np.int32)
    row_src = take(r_src, np.int16)
    redundant = redundant_merged(list(zip(row_struct.tolist(), row_src.tolist(), row_adduct.tolist())),
                                 [r_cel[i] for i in order]) if n_rows else np.zeros(0, bool)
    nmol = np.zeros(len(adducts), dtype=np.int8)
    for i, a in enumerate(adducts.tolist()):
        try:
            nmol[i] = min(chem.parse_adduct(a).n_mol, 127)
        except ValueError:
            nmol[i] = 0
    mass_ok = np.zeros(n_rows, dtype=bool)
    for a_i, a in enumerate(adducts.tolist()):
        sel = np.flatnonzero(row_adduct == a_i)
        if sel.size == 0 or nmol[a_i] == 0:
            continue
        ad = chem.parse_adduct(a)
        theo = (ad.n_mol * mass[row_struct[sel]] + ad.delta_mass - ad.charge * chem.ELECTRON) / abs(ad.charge)
        with np.errstate(invalid="ignore", divide="ignore"):
            mass_ok[sel] = np.abs(row_pmz[sel] - theo) / theo * 1e6 <= PRECURSOR_OK_PPM
    struct_ptr = np.concatenate(([0], np.cumsum(np.bincount(row_struct, minlength=n_struct)))).astype(np.int64)
    return Library(
        row_struct=row_struct, row_pol=take(r_pol, np.int8), row_adduct=row_adduct,
        row_nmol=nmol[row_adduct] if n_rows else np.zeros(0, np.int8),
        row_src=row_src, row_inst=take(r_inst, np.int8), row_pmz=row_pmz,
        row_ce=take(r_ce, np.float32), row_ce_n=take(r_cen, np.int8), row_mass_ok=mass_ok,
        row_redundant=redundant,
        pk_ptr=np.concatenate(([0], np.cumsum(lens_arr))).astype(np.int64),
        pk_mz=cat(mzs, np.float64), pk_it=cat(its, np.float32), pk_w=cat(ws, np.float32),
        pk_rank=cat(ranks, np.int16), adducts=adducts,
        sources=np.array(sorted(src_index, key=src_index.get), dtype=str) if src_index else np.zeros(0, dtype=str),
        struct_key=np.array(keys, dtype=str), struct_smiles=np.array(rep_smiles, dtype=str),
        struct_mass=mass, struct_ptr=struct_ptr, struct_ok=ok, struct_morgan=morgan,
        struct_morgan1=morgan1, struct_maccs=maccs, struct_elements=elements, struct_scaffold=scaffold,
        match_da=match_da)


def as_library(library, n_proc: int = 0) -> Library:
    """Accept a Library, a saved .npz path, or training-schema rows (path / Table / DataFrame)."""
    if isinstance(library, Library):
        return library
    if isinstance(library, (str, bytes)) or hasattr(library, "__fspath__"):
        if str(library).endswith(".npz"):
            return Library.load(library)
    return build_library(library, n_proc=n_proc)

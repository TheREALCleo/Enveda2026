"""A general, target-independent candidate database indexed by neutral mass.

One index per source (PubChem, COCONUT), each a directory of memory-mapped arrays sorted by
monoisotopic mass, built in one streaming pass over each source file:

    mass.npy    float64   neutral monoisotopic mass, ascending
    ident.npy   int64     PubChem CID, or the row number in the COCONUT CSV
    fhash.npy   uint64    hash of the molecular formula string as the source writes it
    proxy.npy   uint64    hash of a cheap 2D identity: stereo marks stripped from the SMILES (PubChem),
                          first InChIKey block (COCONUT). Used only to count and sample distinct
                          structures before the exact metric key is computed for the few selected.
    off.npy, len.npy      position of each SMILES in smiles.bin
    meta.json             counts, what was filtered and why, source file sizes

Nothing here depends on any query, label or test file (data.md, "Candidate artifacts and hidden
reruns"); the mass window of a molecule is applied at query time.

Filtered at build time, with counts in meta.json: records outside pools.index_mass_range; with a net
formal charge (the ten test adducts all assume a neutral molecule); with a '.' in the SMILES (salts
and mixtures: the parent compound has its own record); with an isotope label (a bracket atom starting
with a digit, or D/T in the formula); with an element outside pools.allowed_elements.

Measured on the first 2.5 M PubChem lines (4-core laptop): 14 s, 2.32 M records kept, 96 bytes per
record on disk. Scaled to all of PubChem (124.7 M lines), as ESTIMATES: 10 to 15 minutes on one core,
about 115 M records, about 12 GB on disk and 8 GB of memory while building.
"""
from __future__ import annotations

import csv
import gzip
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import util

ARRAYS = ("mass", "ident", "fhash", "proxy", "off", "len")
_ISOTOPE = r"\[\d"


def hash_strings(values) -> np.ndarray:
    """Deterministic 64-bit hash per string (pandas' keyed SipHash; the same on every machine)."""
    arr = np.asarray(values, dtype=object)
    if arr.size == 0:
        return np.zeros(0, np.uint64)
    return pd.util.hash_array(arr, categorize=False).astype(np.uint64)


def stereo_free(smiles: pd.Series) -> pd.Series:
    """SMILES text with stereo marks removed: the same string for the stereoisomers of one structure
    when the writer orders atoms by connectivity, as PubChem does. A proxy, not an identity."""
    s = smiles.str.replace(r"[@/\\]", "", regex=True)
    return s.str.replace(r"\[(Cl|Br|[BCNOPSFI])H?\]", r"\1", regex=True)


def allowed_pattern(elements) -> str:
    """Regex that consumes a formula made only of the allowed elements (two-letter symbols first)."""
    ordered = sorted(elements, key=lambda e: (-len(e), e))
    return r"^(?:(?:" + "|".join(re.escape(e) for e in ordered) + r")\d*)+$"


class CandIndex:
    """Read-only view of one index directory."""

    def __init__(self, directory):
        self.dir = Path(directory)
        self.meta = util.read_json(self.dir / "meta.json")
        if self.meta is None:
            raise FileNotFoundError(f"no candidate index at {self.dir}")
        for name in ARRAYS:
            setattr(self, name, np.load(self.dir / f"{name}.npy", mmap_mode="r"))
        size = (self.dir / "smiles.bin").stat().st_size
        self.blob = np.memmap(self.dir / "smiles.bin", dtype=np.uint8, mode="r") if size else np.zeros(0, np.uint8)

    def __len__(self) -> int:
        return int(self.mass.shape[0])

    def window(self, mass: float, ppm: float) -> tuple[int, int]:
        if not np.isfinite(mass) or mass <= 0:
            return 0, 0
        d = mass * ppm * 1e-6
        return (int(np.searchsorted(self.mass, mass - d, side="left")),
                int(np.searchsorted(self.mass, mass + d, side="right")))

    def smiles(self, i: int) -> str:
        o = int(self.off[i])
        return bytes(self.blob[o:o + int(self.len[i])]).decode("utf-8")


def _save(out: Path, cols: dict, blob_path: Path, meta: dict) -> None:
    order = np.argsort(cols["mass"], kind="stable")
    for name in ARRAYS:
        np.save(out / f"{name}.npy", np.ascontiguousarray(cols[name][order]))
    meta = dict(meta, n=int(order.size), built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                smiles_bytes=int(blob_path.stat().st_size))
    util.write_json(out / "meta.json", meta)


def _source_record(directory: Path, files) -> dict:
    """Sizes of the source files, plus the hashes source_manifest.json states for them (doctor verifies those)."""
    manifest = util.read_json(directory / "source_manifest.json", {}) or {}
    stated = manifest.get("files", {})
    out = {}
    for f in files:
        rec = {"bytes": Path(f).stat().st_size}
        rec["sha256_in_manifest"] = (stated.get(Path(f).name) or {}).get("sha256") or manifest.get("sha256")
        out[Path(f).name] = rec
    return out


# ----------------------------------------------------------------------------- PubChem
def _gz_chunks(path: Path, names, use, na_col, chunksize: int, max_lines):
    """Chunks of a tab-separated PubChem file with the columns `use` (a subset of `names`, which names
    every column of the file), and the compressed position reached, for progress."""
    raw = open(path, "rb")
    try:
        reader = pd.read_csv(gzip.GzipFile(fileobj=raw), sep="\t", header=None, names=names, usecols=use,
                             dtype={n: (np.float64 if n == na_col else (np.int64 if n == "cid" else str)) for n in use},
                             chunksize=chunksize, quoting=csv.QUOTE_NONE, keep_default_na=False,
                             na_values={na_col: [""]} if na_col else None, nrows=max_lines, engine="c")
        for chunk in reader:
            yield chunk, raw.tell()
    finally:
        raw.close()


def build_pubchem(pubchem_dir: Path, out: Path, pcfg, max_lines=None, chunksize: int = 2_000_000) -> dict:
    """Stream CID-Mass.gz (mass, formula filters) then CID-SMILES.gz (SMILES filters); both are sorted by CID."""
    out.mkdir(parents=True, exist_ok=True)
    mass_gz, smi_gz = pubchem_dir / "CID-Mass.gz", pubchem_dir / "CID-SMILES.gz"
    lo, hi = (float(x) for x in pcfg["index_mass_range"])
    counts = dict(lines_mass=0, no_mass=0, out_of_range=0, charged=0, isotope_formula=0, elements=0,
                  lines_smiles=0, multicomponent=0, isotope_smiles=0, kept=0)
    cid_p, mass_p, fh_p = [], [], []
    prog = util.Progress(mass_gz.stat().st_size / 2 ** 20, "pools: PubChem masses", "MB (compressed)")
    last = 0
    for chunk, pos in _gz_chunks(mass_gz, ["cid", "formula", "mono", "exact"], ["cid", "formula", "mono"], "mono",
                                 chunksize, max_lines):
        counts["lines_mass"] += len(chunk)
        ok = chunk.mono.notna()
        counts["no_mass"] += int((~ok).sum())
        rng_ok = chunk.mono.between(lo, hi)
        counts["out_of_range"] += int((ok & ~rng_ok).sum())
        chunk = chunk[ok & rng_ok]
        keep = np.ones(len(chunk), dtype=bool)
        charged = chunk.formula.str.contains(r"[+-]", regex=True).to_numpy()
        if pcfg["drop_charged"]:
            counts["charged"] += int(charged.sum())
            keep &= ~charged
        labelled = chunk.formula.str.contains(r"[DT](?![a-z])|\[", regex=True).to_numpy()
        if pcfg["drop_isotope_labelled"]:
            counts["isotope_formula"] += int((keep & labelled).sum())
            keep &= ~labelled
        bare = chunk.formula.str.replace(r"[+-]\d*$", "", regex=True)
        el_ok = bare.str.match(allowed_pattern(pcfg["allowed_elements"])).to_numpy() | labelled
        counts["elements"] += int((keep & ~el_ok).sum())
        keep &= el_ok
        chunk = chunk[keep]
        cid_p.append(chunk.cid.to_numpy(np.int64))
        mass_p.append(chunk.mono.to_numpy(np.float64))
        fh_p.append(hash_strings(chunk.formula.to_numpy(object)))
        prog.update((pos - last) / 2 ** 20)
        last = pos
    prog.finish()
    cid = np.concatenate(cid_p) if cid_p else np.zeros(0, np.int64)
    mass = np.concatenate(mass_p) if mass_p else np.zeros(0)
    fh = np.concatenate(fh_p) if fh_p else np.zeros(0, np.uint64)
    if cid.size > 1 and not (np.diff(cid) > 0).all():
        order = np.argsort(cid, kind="stable")
        cid, mass, fh = cid[order], mass[order], fh[order]

    blob_path = out / "smiles.bin"
    pos_p, off_p, len_p, px_p = [], [], [], []
    offset, last = 0, 0
    prog = util.Progress(smi_gz.stat().st_size / 2 ** 20, "pools: PubChem SMILES", "MB (compressed)")
    with open(blob_path, "wb") as blob:
        for chunk, fpos in _gz_chunks(smi_gz, ["cid", "smiles"], ["cid", "smiles"], None, chunksize, max_lines):
            counts["lines_smiles"] += len(chunk)
            c = chunk.cid.to_numpy(np.int64)
            at = np.searchsorted(cid, c)
            hit = (at < cid.size)
            hit[hit] &= cid[at[hit]] == c[hit]
            chunk, at = chunk[hit], at[hit]
            keep = np.ones(len(chunk), dtype=bool)
            multi = chunk.smiles.str.contains(".", regex=False).to_numpy()
            if pcfg["drop_multicomponent"]:
                counts["multicomponent"] += int(multi.sum())
                keep &= ~multi
            iso = chunk.smiles.str.contains(_ISOTOPE, regex=True).to_numpy()
            if pcfg["drop_isotope_labelled"]:
                counts["isotope_smiles"] += int((keep & iso).sum())
                keep &= ~iso
            chunk, at = chunk[keep], at[keep]
            enc = [s.encode("utf-8") for s in chunk.smiles]
            lens = np.fromiter((len(b) for b in enc), dtype=np.int64, count=len(enc))
            blob.write(b"".join(enc))
            off_p.append(offset + np.concatenate(([0], np.cumsum(lens)[:-1])) if len(enc) else np.zeros(0, np.int64))
            offset += int(lens.sum())
            len_p.append(lens)
            pos_p.append(at)
            px_p.append(hash_strings(stereo_free(chunk.smiles).to_numpy(object)))
            prog.update((fpos - last) / 2 ** 20)
            last = fpos
    prog.finish()
    at = np.concatenate(pos_p) if pos_p else np.zeros(0, np.int64)
    counts["kept"] = int(at.size)
    cols = {"mass": mass[at], "ident": cid[at], "fhash": fh[at],
            "proxy": np.concatenate(px_p) if px_p else np.zeros(0, np.uint64),
            "off": (np.concatenate(off_p) if off_p else np.zeros(0)).astype(np.uint64),
            "len": (np.concatenate(len_p) if len_p else np.zeros(0)).astype(np.uint32)}
    meta = {"source": "pubchem", "counts": counts, "filters": filters_record(pcfg), "max_lines": max_lines,
            "files": _source_record(pubchem_dir, [mass_gz, smi_gz])}
    _save(out, cols, blob_path, meta)
    return meta


# ----------------------------------------------------------------------------- COCONUT
COCONUT_COLS = ["identifier", "canonical_smiles", "standard_inchi_key", "exact_molecular_weight",
                "molecular_formula", "formal_charge"]


def build_coconut(coconut_dir: Path, out: Path, pcfg, max_rows=None, chunksize: int = 100_000) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    zips = sorted(coconut_dir.glob("coconut_csv*.zip"))
    if not zips:
        raise FileNotFoundError(f"no coconut_csv*.zip under {coconut_dir}")
    lo, hi = (float(x) for x in pcfg["index_mass_range"])
    counts = dict(rows=0, no_smiles_or_mass=0, out_of_range=0, charged=0, multicomponent=0, isotope=0, elements=0, kept=0)
    blob_path = out / "smiles.bin"
    cols = {k: [] for k in ARRAYS}
    offset, row0 = 0, 0
    with zipfile.ZipFile(zips[-1]) as zf, open(blob_path, "wb") as blob:
        member = [m for m in zf.namelist() if m.lower().endswith(".csv")][0]
        size = zf.getinfo(member).file_size
        prog = util.Progress(size / 2 ** 20, "pools: COCONUT", "MB")
        with zf.open(member) as fh:
            for chunk in pd.read_csv(fh, usecols=COCONUT_COLS, chunksize=chunksize, nrows=max_rows, low_memory=False,
                                     dtype={"identifier": str, "canonical_smiles": str, "standard_inchi_key": str,
                                            "molecular_formula": str}):
                n = len(chunk)
                chunk = chunk.assign(row=np.arange(row0, row0 + n))
                row0 += n
                counts["rows"] += n
                ok = chunk.canonical_smiles.notna() & chunk.exact_molecular_weight.notna()
                counts["no_smiles_or_mass"] += int((~ok).sum())
                chunk = chunk[ok]
                in_range = chunk.exact_molecular_weight.between(lo, hi)
                counts["out_of_range"] += int((~in_range).sum())
                chunk = chunk[in_range]
                keep = np.ones(len(chunk), dtype=bool)
                charged = chunk.formal_charge.fillna(0).to_numpy() != 0
                if pcfg["drop_charged"]:
                    counts["charged"] += int(charged.sum())
                    keep &= ~charged
                multi = chunk.canonical_smiles.str.contains(".", regex=False).to_numpy()
                if pcfg["drop_multicomponent"]:
                    counts["multicomponent"] += int((keep & multi).sum())
                    keep &= ~multi
                iso = chunk.canonical_smiles.str.contains(_ISOTOPE, regex=True).to_numpy()
                if pcfg["drop_isotope_labelled"]:
                    counts["isotope"] += int((keep & iso).sum())
                    keep &= ~iso
                formula = chunk.molecular_formula.fillna("").str.replace(r"[+-]\d*$", "", regex=True)
                el_ok = formula.str.match(allowed_pattern(pcfg["allowed_elements"])).to_numpy()
                counts["elements"] += int((keep & ~el_ok).sum())
                keep &= el_ok
                chunk = chunk[keep]
                enc = [s.encode("utf-8") for s in chunk.canonical_smiles]
                lens = np.fromiter((len(b) for b in enc), dtype=np.int64, count=len(enc))
                blob.write(b"".join(enc))
                cols["off"].append(offset + np.concatenate(([0], np.cumsum(lens)[:-1])) if len(enc) else np.zeros(0, np.int64))
                offset += int(lens.sum())
                cols["len"].append(lens)
                cols["mass"].append(chunk.exact_molecular_weight.to_numpy(np.float64))
                cols["ident"].append(chunk.row.to_numpy(np.int64))
                cols["fhash"].append(hash_strings(chunk.molecular_formula.fillna("").to_numpy(object)))
                first_block = chunk.standard_inchi_key.str[:14]
                proxy_text = first_block.where(first_block.notna(), stereo_free(chunk.canonical_smiles))
                cols["proxy"].append(hash_strings(proxy_text.to_numpy(object)))
                prog.update(fh.tell() / 2 ** 20 - prog.done)
        prog.finish()
    dtypes = {"mass": np.float64, "ident": np.int64, "fhash": np.uint64, "proxy": np.uint64, "off": np.uint64, "len": np.uint32}
    cat = {k: (np.concatenate(v) if v else np.zeros(0)).astype(dtypes[k]) for k, v in cols.items()}
    counts["kept"] = int(cat["mass"].size)
    meta = {"source": "coconut", "counts": counts, "filters": filters_record(pcfg), "max_rows": max_rows,
            "files": _source_record(coconut_dir, [zips[-1]])}
    _save(out, cat, blob_path, meta)
    return meta


def filters_record(pcfg) -> dict:
    return {k: pcfg[k] for k in ("index_mass_range", "allowed_elements", "drop_charged", "drop_multicomponent",
                                 "drop_isotope_labelled")}


def ensure_indices(paths, pcfg, rebuild: bool = False) -> dict:
    """Open both indices, building whichever is missing or was built with other filters."""
    out = {}
    for name, builder, src, limit in (("pubchem", build_pubchem, paths.pubchem, pcfg.get("pubchem_max_lines")),
                                      ("coconut", build_coconut, paths.coconut, pcfg.get("coconut_max_rows"))):
        d = paths.cand_db / name
        meta = util.read_json(d / "meta.json")
        stale = meta is not None and (meta.get("filters") != util.json_roundtrip(filters_record(pcfg))
                                      or meta.get("max_lines", meta.get("max_rows")) != limit)
        if meta is None or stale or rebuild:
            util.log(f"pools: building the {name} index at {d}" + (" (settings changed)" if stale else ""))
            t0 = time.time()
            meta = builder(src, d, pcfg, limit)
            util.log(f"pools: {name} index: {meta['counts']['kept']:,} records kept in {util.fmt_seconds(time.time() - t0)}; "
                     f"dropped {dict((k, v) for k, v in meta['counts'].items() if k not in ('kept',))}")
        out[name] = CandIndex(d)
    return out

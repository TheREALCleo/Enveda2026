"""Compute every feature family for a set of spectra and candidate pairs.

    python -m features.tools.build_features --regime class2
    python -m features.tools.build_features --regime class1_strict --molecules 80
    python -m features.tools.build_features --regime class2 --fragment-ppm 8 --no-library --no-priors

A run at a non-default tolerance writes features_<regime>_<tag>.parquet (tag defaults to
ppm<value>[_abs<mDa>]), so the outputs verified at the MassTol defaults are never overwritten;
compare the two with python -m features.tools.audit --compare <tag>. The fragment tolerance
reaches F1, F2, F3-cf and F4; F3-cs has no tolerance and F5 reads only the precursor window, so
--no-library --no-priors is enough for a tolerance comparison and takes a few minutes.

`build_all` is the one entry point for training and inference runs: it calls
the six families in dependency order (F4 reads the frames of F1, F2 and F3)
and `ranker_matrix` joins the ranker features onto the pair grid.

The command line runs it on the local sample and writes
data/fe_sample/features_<regime>.parquet (git-ignored).
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from features.common.chem import DEFAULT_TOL, MassTol
from features.common.paths import SAMPLE_DIR

REGIMES = ("class1", "class1_strict", "class2")


def build_all(spectra, pairs, library=None, exclude=None, priors=None, tol=DEFAULT_TOL,
              electron_offset=None, log=print) -> dict:
    """Return {'qa', 'qc', 'cs', 'cf', 'pm', 'pl'} frames with every returned column.

    spectra: test-schema rows. pairs: molecule_id, cand_key, smiles (formula optional).
    library: an f5_pl Library, or None to skip F5. exclude: molecule_id -> structure keys
    (or (key, ingest_lib) tuples) whose library rows are hidden for that molecule.
    priors: f3_cs PriorTables, or None to leave the four cs_prior_ columns NaN.
    electron_offset: 1.0 if positive-mode m/z carry the electron-mass error seen in the
    training sources, 0.0 if not. None measures it from the spectra (label-free); when
    too few molecules have both polarities the training value 1.0 is kept and logged.
    The value goes to F4 (Params.electron_offset) and to F3-cf (cf_err_ppm_abs and
    cf_err_ppm_sd), so mass errors are centred on zero for training rows (1.0) and for
    corrected test rows (0.0) alike. It is never None downstream: the corrected state is
    the pipeline default. One value serves precursor and fragment m/z because the published
    processing code applies a single m/z calibrator to both (enveda-180 ms_prepper/pipeline.py,
    read 2026-10-10). It is measured on precursor m/z only: if a test set were ever corrected
    in fragments but not in precursors, or the reverse, pass electron_offset explicitly.
    """
    from features.f1_qa import compute as f1
    from features.f2_qc import compute as f2
    from features.f3_cf import compute as f3cf
    from features.f3_cs import compute as f3cs
    from features.f4_pm import compute as f4

    out, t0 = {}, time.time()

    def step(name, frame):
        out[name] = frame
        log(f"  {name}: {frame.shape[0]:,} x {frame.shape[1]}  ({time.time() - t0:.0f}s)")

    step("qa", f1.compute(spectra, tol))
    step("qc", f2.compute(spectra, tol))
    cands = pairs.drop_duplicates("cand_key")[["cand_key", "smiles"]]
    step("cs", f3cs.compute(cands, priors=priors))

    if electron_offset is None:
        found = f4.detect_electron_offset(spectra)
        electron_offset = found["electron_offset"]
        log(f"  electron-mass gap {found['gap_mda']:+.3f} mDa over {found['n']} molecules "
            f"-> offset {'undecided, keeping 1.0' if electron_offset is None else electron_offset}")
        electron_offset = 1.0 if electron_offset is None else electron_offset
    params = f4.Params(electron_offset=float(electron_offset))
    # one switch for both families that read fragment m/z against theory: F4 (precursor and fragment
    # offsets) and F3-cf (cf_err_ppm_abs, cf_err_ppm_sd), with the same fragment offset in mDa
    step("cf", f3cf.compute(spectra, pairs, tol, electron_offset=float(electron_offset),
                            frag_offset_mda_pos=params.frag_offset_mda_pos))
    step("pm", f4.compute(spectra, pairs, tol, qc=out["qc"], cs=out["cs"], qa=out["qa"], params=params))

    if library is not None:
        from features.f5_pl import compute as f5
        step("pl", f5.compute(spectra, pairs, library, exclude=exclude, tol=tol))
    return out


def ranker_names() -> dict:
    """Family key -> names of its ranker features (status neither interface nor dropped)."""
    import importlib
    mods = {"qa": "f1_qa", "qc": "f2_qc", "cs": "f3_cs", "cf": "f3_cf", "pm": "f4_pm", "pl": "f5_pl"}
    return {k: list(importlib.import_module(f"features.{m}.compute").RANKER_FEATURES)
            for k, m in mods.items()}


def ranker_matrix(frames: dict, pairs) -> pd.DataFrame:
    """Join the ranker features of every family onto (molecule_id, cand_key)."""
    names = ranker_names()
    index = pd.MultiIndex.from_frame(pairs[["molecule_id", "cand_key"]])
    parts = []
    for key in ("qa", "qc"):
        if key in frames:
            parts.append(frames[key][names[key]].reindex(index.get_level_values("molecule_id")).set_axis(index))
    if "cs" in frames:
        cs = frames["cs"][names["cs"]]
        cs = cs[~cs.index.duplicated()]
        parts.append(cs.reindex(index.get_level_values("cand_key")).set_axis(index))
    for key in ("cf", "pm", "pl"):
        if key in frames:
            frame = frames[key][names[key]]
            parts.append(frame[~frame.index.duplicated()].reindex(index))
    return pd.concat(parts, axis=1).astype("float32")


def tolerance(fragment_ppm=None, fragment_abs=None, tag: str = ""):
    """(MassTol, output tag) for a run; the tag is empty only at the shared defaults."""
    tol = MassTol(fragment_ppm=DEFAULT_TOL.fragment_ppm if fragment_ppm is None else float(fragment_ppm),
                  fragment_abs=DEFAULT_TOL.fragment_abs if fragment_abs is None else float(fragment_abs))
    if not tag and tol != DEFAULT_TOL:
        tag = f"ppm{tol.fragment_ppm:g}" + ("" if tol.fragment_abs == DEFAULT_TOL.fragment_abs
                                             else f"_abs{tol.fragment_abs * 1e3:g}")
    return tol, tag


def sample_exclude(regime: str, labels) -> dict:
    """Exclusion map for the local sample; see features/f5_pl/REPORT.md, 'Three regimes'."""
    if regime == "class1":
        return {}
    if regime == "class1_strict":
        return {r.molecule_id: {(r.metric_key, r.source_lib)} for r in labels.itertuples()}
    if regime == "class2":
        return {r.molecule_id: {r.metric_key} for r in labels.itertuples()}
    raise ValueError(f"regime must be one of {REGIMES}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--regime", choices=REGIMES, default="class2")
    ap.add_argument("--molecules", type=int, default=0, help="use only the first N sample molecules")
    ap.add_argument("--fragment-ppm", type=float, default=None, help="MassTol.fragment_ppm for this run (default 10)")
    ap.add_argument("--fragment-abs", type=float, default=None, help="MassTol.fragment_abs in Da (default 0.003)")
    ap.add_argument("--tag", default="", help="suffix of the output file; set automatically for a non-default tolerance")
    ap.add_argument("--no-library", action="store_true", help="skip F5 (it does not read the fragment tolerance)")
    ap.add_argument("--no-priors", action="store_true", help="leave the cs_prior_ columns NaN (saves about 5 minutes)")
    args = ap.parse_args()
    tol, tag = tolerance(args.fragment_ppm, args.fragment_abs, args.tag)

    from features.common import sample
    from features.f3_cs.priors import load_sample_tables
    from features.f5_pl.build_cache import load_sample_library

    spectra, labels, cands = sample.load_queries(), sample.load_labels(), sample.load_candidates()
    if args.molecules:
        keep = labels.molecule_id.head(args.molecules)
        spectra, cands = spectra[spectra.molecule_id.isin(keep)], cands[cands.molecule_id.isin(keep)]
        labels = labels[labels.molecule_id.isin(keep)]
    pairs = cands[["molecule_id", "cand_key", "smiles", "formula"]]
    print(f"{labels.shape[0]} molecules, {len(spectra):,} spectra, {len(pairs):,} pairs, regime {args.regime}, {tol}")
    t0 = time.time()
    frames = build_all(spectra, pairs, library=None if args.no_library else load_sample_library(),
                       priors=None if args.no_priors else load_sample_tables(),
                       exclude=sample_exclude(args.regime, labels), tol=tol)
    matrix = ranker_matrix(frames, pairs)
    out = SAMPLE_DIR / f"features_{args.regime}{'_' + tag if tag else ''}.parquet"
    matrix.reset_index().to_parquet(out, index=False)
    print(f"{matrix.shape[1]} ranker features x {matrix.shape[0]:,} pairs in {time.time() - t0:.0f}s -> {out.name}")


if __name__ == "__main__":
    main()

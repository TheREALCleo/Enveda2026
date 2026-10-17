"""Design-data variants of the ae_llr score (np_dev and an E180 sample only; never NP-45).

    python -I features/f1_qa_v2/design_variants.py --work <run> --tables <t> --proto <dir>/proto_design.parquet --out <dir>

For the molecules in --proto (as made by proto_eval.py --tag design), recomputes per pair:
    k5 / k20 / k80   ae_llr with SHRINK pseudo-counts 5, 20 (default), 80
    noarom           ae_llr without aromatic ring openings (coarse type R:ar*)
    acyclic          ae_llr over acyclic cuts only
    pos_share        share of the molecule's spectra whose per-spectrum LLR is > 0
    spread           max minus min per-spectrum LLR (lower is more consistent)
and reports within-pool AUC (all decoys / same formula) per stratum. Writes <out>/variants.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from features.f1_qa_v2.proto_eval import LOWER_IS_BETTER, within_pool_auc  # noqa: E402

_S: dict = {}
VARIANTS = ["v_k5", "v_k20", "v_k80", "v_noarom", "v_acyclic", "v_pos_share", "v_spread", "v_pool_band",
            "v_pool_all"]


def pooled(t, rep):
    """A copy of Tables t whose conditions are merged: condition k is counted as rep[k]."""
    from features.f1_qa_v2.tables import Contrib, Tables
    rep = np.asarray(rep)
    fine = {}
    for kind in ("true", "decoy"):
        a = np.zeros_like(t.fine[kind])
        for k in range(a.shape[1]):
            a[:, rep[k]] += t.fine[kind][:, k]
        fine[kind] = a
    cons = {kind: Contrib(c.keys, c.ptr, c.fine, rep[np.asarray(c.cond)].astype(np.int8), c.cnt)
            for kind, c in t.contrib.items()}
    return Tables(t.fine_vocab, t.coarse_vocab, t.fine2coarse, fine["true"], fine["decoy"], cons["true"],
                  cons["decoy"])


def _init(tables_dir):
    from features.f1_qa_v2.compute import Scorer
    from features.f1_qa_v2.tables import Tables
    from features.f1_qa_v2.observe import CLASSES, N_COND
    t = Tables.load(Path(tables_dir), mmap=False)
    _S["sc"] = Scorer(t, None)
    _S["rep_band"] = [k % len(CLASSES) for k in range(N_COND)]       # one condition per ion class
    _S["rep_all"] = [0] * N_COND
    _S["t_band"] = pooled(t, _S["rep_band"])
    _S["t_all"] = pooled(t, _S["rep_all"])


def _run(task):
    from features.f1_qa_v2 import observe as obs
    from features.f1_qa_v2 import tables as tb
    spectra, pairs, hidden = task
    sc = _S["sc"]
    by_mol = {m: obs.prepare(sub) for m, sub in spectra.groupby("molecule_id", sort=False)}
    out = []
    for mid, key, smi in zip(pairs.molecule_id, pairs.cand_key, pairs.smiles):
        rec = {"molecule_id": mid, "cand_key": key}
        ev, ids = sc.candidate(key, smi)
        specs = by_mol.get(mid, [])
        if ev is None or ev.n == 0 or not specs:
            out.append(rec)
            continue
        f, c = ids
        h = hidden.get(mid)
        hide = (key,) if not h or h == key else (key, h)
        arom = np.array([x.startswith("R:ar") for x in ev.coarse])
        acyc = np.array([x.startswith("A:") for x in ev.coarse])
        per = {k: [] for k in ("k5", "k20", "k80", "noarom", "acyclic", "pool_band", "pool_all")}
        for sp in specs:
            oc, _ = obs.outcomes(ev, sp)
            r = np.arange(ev.n)
            for k, K in (("k5", 5.0), ("k20", 20.0), ("k80", 80.0)):
                tb.SHRINK = K
                pr = sc.t.lookup(f, c, sp.cond, hide)
                le = np.log(pr["true"][r, oc]) - np.log(pr["decoy"][r, oc])
                per[k].append(float(le.sum()))
                if K == 20.0:
                    per["noarom"].append(float(le[~arom].sum()))
                    per["acyclic"].append(float(le[acyc].sum()))
            tb.SHRINK = 20.0
            for k in ("band", "all"):
                pr = _S[f"t_{k}"].lookup(f, c, _S[f"rep_{k}"][sp.cond], hide)
                le = np.log(pr["true"][r, oc]) - np.log(pr["decoy"][r, oc])
                per[f"pool_{k}"].append(float(le.sum()))
        for k, v in per.items():
            rec[f"v_{k}"] = float(np.mean(v))
        rec["v_pos_share"] = float(np.mean(np.array(per["k20"]) > 0))
        rec["v_spread"] = float(np.max(per["k20"]) - np.min(per["k20"]))
        out.append(rec)
    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--proto", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()
    work = Path(args.work)
    proto = pd.read_parquet(args.proto)
    if set(proto.stratum) & {"np"}:
        raise SystemExit("design_variants is for design strata only (np_dev, e180); NP-45 is not allowed here")
    mols = pd.read_parquet(work / "split" / "molecules.parquet", columns=["molecule_id", "metric_key"])
    keep = set(proto.molecule_id)
    truth = dict(zip(mols.molecule_id, mols.metric_key))
    q = pd.read_parquet(work / "split" / "queries.parquet")
    q = q[q.molecule_id.isin(keep)]
    pools = pd.read_parquet(work / "pools" / "pools.parquet", columns=["molecule_id", "cand_key", "smiles"])
    pools = pools[pools.molecule_id.isin(keep)]
    ids = sorted(keep)
    n = args.workers * 4
    tasks = []
    for i in range(n):
        s = set(ids[i::n])
        tasks.append((q[q.molecule_id.isin(s)], pools[pools.molecule_id.isin(s)], {m: truth[m] for m in s}))
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.tables,)) as ex:
        res = pd.concat(list(ex.map(_run, tasks)), ignore_index=True)
    df = proto[["molecule_id", "cand_key", "is_true", "same_formula", "stratum"]].merge(res, on=["molecule_id", "cand_key"])
    LOWER_IS_BETTER.add("v_spread")
    rows = []
    for s, part in df.groupby("stratum"):
        for c in VARIANTS:
            a, _ = within_pool_auc(part, c, False)
            ai, ni = within_pool_auc(part, c, True)
            rows.append({"stratum": s, "variant": c, "auc_all": a, "auc_iso": ai, "n_iso": ni})
    t = pd.DataFrame(rows)
    t.to_csv(Path(args.out) / "variants.csv", index=False)
    print(t.round(3).to_string(index=False))
    print(f"design_variants: {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

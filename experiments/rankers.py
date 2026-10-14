"""Rankers behind one interface, the GPU check, and the GPU memory arithmetic.

Why these three (sources read 2026-10-08 to 2026-10-11; Research/class-2-known-structure.md section 6
has the notebook readings):

  xgb  XGBoost LambdaMART on the GPU (primary). Gradient-boosted trees over a few hundred engineered
       columns is what every public pipeline at 0.40 and above uses: four LightGBM boosters over 160
       features in the main engine, and one public notebook (remagen, "v29 PairTail") swaps in an
       XGBoost pairwise LambdaRank truncated at 25. XGBoost is the one of the three with a maintained
       CUDA histogram trainer in its Windows wheel (xgboost.readthedocs.io/en/stable/install.html),
       so it is the model that uses the laptop's card. Objective rank:ndcg with the top-25 pair
       method; with one relevant candidate per molecule MAP@25 is MRR@25, which is the metric used
       for early stopping (`map@25-`).
  lgb  LightGBM lambdarank on the CPU (cross-check). A different implementation of the same family
       (leaf-wise trees, its own binning and lambda gradients), and the library the public main
       engine uses. If a feature set helps under one and not the other, the result is the model's.
  hgb  scikit-learn HistGradientBoostingClassifier, pointwise (cross-check). The public second engine
       is exactly this: binary labels, no query grouping, depth 6, 500 iterations. It answers whether
       a gain needs a ranking loss at all. MS2Query's random forest over hit features is the same
       idea with bagging; it is not built here because the two cross-checks above already differ
       from the primary in loss and in implementation.

Licences (all OSI-approved, commercial use allowed): XGBoost Apache-2.0, LightGBM MIT, scikit-learn
BSD-3-Clause.

All three take rows grouped by (molecule, regime), stop early on held-out molecules by MRR@25, and
return scores where higher is better. Missing values stay NaN: all three handle them natively.
"""
from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

MODELS = ("xgb", "lgb", "hgb")


@dataclass
class Fit:
    scores: list                 # one float32 array per matrix in `predict`
    best_iter: int
    es_metric: float             # MRR@25 on the early-stopping molecules at best_iter (the library's own tie order)
    seconds: float
    device: str
    note: str = ""
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- GPU
def ellpack_gb(n_rows: int, n_cols: int, max_bin: int = 256) -> float:
    """Estimated GPU memory of XGBoost's binned training matrix.

    The histogram trainer stores one bin index per cell. With missing values present the index is
    global over all features, so it needs ceil(log2(n_cols * max_bin + 1)) bits: 17 bits for 426
    columns at 256 bins, 19 bits for 1,287. This is the documented layout of the ELLPACK page, not a
    measurement on the laptop; gradients, histograms and the desktop need the rest of the card.
    """
    bits = math.ceil(math.log2(n_cols * max_bin + 1))
    return n_rows * n_cols * bits / 8 / 2 ** 30


def max_rows_for(budget_gb: float, n_cols: int, max_bin: int = 256) -> int:
    bits = math.ceil(math.log2(n_cols * max_bin + 1))
    return int(budget_gb * 2 ** 30 * 8 / (n_cols * bits))


def gpu_probe(threads: int = 1) -> dict:
    """Train a tiny ranker with device='cuda' and report whether the GPU really did the work.

    A CPU-only build (xgboost-cpu) does not raise: it warns and trains on the CPU, so the build flag
    and the device the booster reports are both checked. Any exception (an unsupported card, a driver
    too old for the wheel's CUDA runtime, no memory) is caught and returned as the reason.
    """
    out = {"ok": False, "reason": "", "seconds": 0.0, "xgboost": None, "built_with_cuda": None}
    try:
        import xgboost as xgb
    except Exception as exc:  # noqa: BLE001
        out["reason"] = f"xgboost cannot be imported: {type(exc).__name__}: {exc}"
        return out
    out["xgboost"] = xgb.__version__
    out["built_with_cuda"] = bool(xgb.build_info().get("USE_CUDA"))
    if not out["built_with_cuda"]:
        out["reason"] = ("this XGBoost build has no CUDA support (the xgboost-cpu wheel?); "
                         "install the full wheel: pip install xgboost==" + xgb.__version__)
        return out
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 16)).astype(np.float32)
    qid = np.repeat(np.arange(200), 20)
    y = (rng.random(4000) < 0.05).astype(np.float32)
    t0 = time.time()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            d = xgb.QuantileDMatrix(x, label=y, qid=qid, max_bin=64, nthread=threads)
            bst = xgb.train({"objective": "rank:ndcg", "tree_method": "hist", "device": "cuda", "max_bin": 64,
                             "max_depth": 4, "nthread": threads, "verbosity": 0}, d, 20)
            device = json.loads(bst.save_config())["learner"]["generic_param"].get("device", "")
            bst.predict(xgb.DMatrix(x[:100]))
        out["seconds"] = round(time.time() - t0, 2)
        if not str(device).startswith("cuda"):
            msgs = "; ".join(str(w.message).strip().splitlines()[-1][:200] for w in caught)
            out["reason"] = f"XGBoost moved the job to '{device}': {msgs or 'no usable GPU found'}"
            return out
        out["ok"] = True
    except Exception as exc:  # noqa: BLE001 - the whole point is to survive an unsupported card
        out["reason"] = f"training on the GPU failed: {type(exc).__name__}: {str(exc).strip()[:400]}"
    return out


def resolve_device(model: str, threads: int, want_gpu: bool = True, log=print) -> tuple[str, dict]:
    """('cuda' or 'cpu', probe record). Says clearly when it falls back."""
    if model != "xgb" or not want_gpu:
        return "cpu", {"ok": False, "reason": "not requested" if model == "xgb" else f"{model} trains on the CPU"}
    probe = gpu_probe(threads)
    if probe["ok"]:
        log(f"GPU check passed in {probe['seconds']} s: XGBoost {probe['xgboost']} trains on the card")
        return "cuda", probe
    log("=" * 78)
    log(f"GPU TRAINING IS NOT AVAILABLE: {probe['reason']}")
    log(f"Falling back to the CPU histogram trainer on {threads} threads. Results are the same kind of model, only slower.")
    log("=" * 78)
    return "cpu", probe


# ----------------------------------------------------------------------------- shared helpers
def _qid(sizes: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)


def mrr_of(scores: np.ndarray, y: np.ndarray, sizes: np.ndarray, k: int = 25) -> float:
    from experiments.metric import group_rr
    return float(group_rr(_qid(sizes), scores, y > 0.5, k=k).rr.mean())


# ----------------------------------------------------------------------------- XGBoost
def _fit_xgb(p, xtr, ytr, gtr, wtr, xes, yes, ges, predict, seed, threads, device, cache=None) -> Fit:
    import xgboost as xgb
    t0 = time.time()
    params = {
        "objective": p["objective"], "eval_metric": "map@25-", "tree_method": "hist", "device": device,
        "eta": float(p["eta"]), "max_depth": int(p["max_depth"]), "min_child_weight": float(p["min_child_weight"]),
        "subsample": float(p["subsample"]), "colsample_bytree": float(p["colsample_bytree"]),
        "lambda": float(p["reg_lambda"]), "max_bin": int(p["max_bin"]),
        "lambdarank_pair_method": p["lambdarank_pair_method"],
        "lambdarank_num_pair_per_sample": int(p["lambdarank_num_pair_per_sample"]),
        "seed": int(seed), "nthread": int(threads), "verbosity": 0}
    key = ("xgb", int(p["max_bin"]))
    if cache is not None and key in cache:          # the binned matrices of this fold, built for an earlier seed
        dtr, des, dpred = cache[key]
    else:
        dtr = xgb.QuantileDMatrix(xtr, label=ytr, qid=_qid(gtr), weight=wtr, max_bin=int(p["max_bin"]), nthread=int(threads))
        des = xgb.QuantileDMatrix(xes, label=yes, qid=_qid(ges), ref=dtr, max_bin=int(p["max_bin"]), nthread=int(threads))
        dpred = [xgb.DMatrix(x, nthread=int(threads)) for x in predict]
        if cache is not None:
            cache[key] = (dtr, des, dpred)
    history: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bst = xgb.train(params, dtr, int(p["rounds"]), evals=[(des, "es")], evals_result=history,
                        early_stopping_rounds=int(p["early_stopping"]), verbose_eval=False)
        best = int(bst.best_iteration)
        used = json.loads(bst.save_config())["learner"]["generic_param"].get("device", device)
        scores = [bst.predict(d, iteration_range=(0, best + 1)).astype(np.float32) for d in dpred]
    note = "" if str(used).startswith(device) else f"requested {device}, XGBoost used {used}"
    return Fit(scores, best + 1, float(history["es"]["map@25-"][best]), time.time() - t0, str(used), note)


# ----------------------------------------------------------------------------- LightGBM
def _fit_lgb(p, xtr, ytr, gtr, wtr, xes, yes, ges, predict, seed, threads, device, cache=None) -> Fit:
    import lightgbm as lgb
    t0 = time.time()
    params = {
        "objective": p["objective"], "metric": "map", "eval_at": [25],
        "lambdarank_truncation_level": int(p["lambdarank_truncation_level"]), "learning_rate": float(p["learning_rate"]),
        "num_leaves": int(p["num_leaves"]), "min_data_in_leaf": int(p["min_data_in_leaf"]),
        "feature_fraction": float(p["feature_fraction"]), "bagging_fraction": float(p["bagging_fraction"]),
        "bagging_freq": int(p["bagging_freq"]), "lambda_l2": float(p["lambda_l2"]), "max_bin": int(p["max_bin"]),
        "seed": int(seed), "num_threads": int(threads), "verbose": -1, "force_col_wise": True, "deterministic": True}
    row_w = None if wtr is None else np.repeat(np.asarray(wtr, dtype=np.float32), gtr)
    ds = lgb.Dataset(xtr, label=ytr, group=gtr, weight=row_w, free_raw_data=False)
    dv = lgb.Dataset(xes, label=yes, group=ges, reference=ds)
    history: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = lgb.train(params, ds, int(p["rounds"]), valid_sets=[dv], valid_names=["es"],
                          callbacks=[lgb.early_stopping(int(p["early_stopping"]), verbose=False),
                                     lgb.record_evaluation(history)])
    best = int(model.best_iteration or model.current_iteration())
    scores = [model.predict(x, num_iteration=best, num_threads=int(threads)).astype(np.float32) for x in predict]
    metric_name = next(iter(history["es"]))
    return Fit(scores, best, float(history["es"][metric_name][best - 1]), time.time() - t0, "cpu")


# ----------------------------------------------------------------------------- HistGradientBoosting
def _fit_hgb(p, xtr, ytr, gtr, wtr, xes, yes, ges, predict, seed, threads, device, cache=None) -> Fit:
    from sklearn.ensemble import HistGradientBoostingClassifier
    t0 = time.time()
    row_w = None if wtr is None else np.repeat(np.asarray(wtr, dtype=np.float64), gtr)
    clf = HistGradientBoostingClassifier(max_depth=int(p["max_depth"]), learning_rate=float(p["learning_rate"]),
                                         min_samples_leaf=int(p["min_samples_leaf"]), max_iter=int(p["max_iter"]),
                                         early_stopping=False, random_state=int(seed))
    # A column that is NaN in every training row cannot split, and scikit-learn 1.9 fails while binning it
    # (sliding_window_view over zero distinct values), so drop it from every matrix; the model is unchanged.
    keep = ~np.isnan(np.asarray(xtr, dtype=np.float32)).all(axis=0)
    if not keep.all():
        xtr, xes, predict = xtr[:, keep], xes[:, keep], [x[:, keep] for x in predict]
    clf.fit(xtr, ytr.astype(np.int8), sample_weight=row_w)
    n_iter, every = int(clf.n_iter_), int(p["check_every"])
    best, best_mrr = n_iter, -1.0
    for i, s in enumerate(clf.staged_decision_function(xes), 1):
        if i % every == 0 or i == n_iter:
            m = mrr_of(np.asarray(s).ravel(), yes, ges)
            if m > best_mrr + 1e-12:
                best, best_mrr = i, m
    scores = []
    for x in predict:
        for i, s in enumerate(clf.staged_decision_function(x), 1):
            if i == best:
                scores.append(np.asarray(s).ravel().astype(np.float32))
                break
    return Fit(scores, best, best_mrr, time.time() - t0, "cpu")


_FITTERS = {"xgb": _fit_xgb, "lgb": _fit_lgb, "hgb": _fit_hgb}


def fit_predict(model: str, params: dict, xtr, ytr, gtr, wtr, xes, yes, ges, predict, seed: int, threads: int,
                device: str = "cpu", log=print, cache: dict | None = None) -> Fit:
    """Train on (xtr, ytr) grouped by sizes gtr with group weights wtr; stop on (xes, yes, ges); score `predict`.

    Rows of each matrix are contiguous by group. If the GPU fails mid-run (out of memory, a driver
    reset) the fit is repeated on the CPU and the Fit says so. `cache` is a dict the caller keeps for
    one set of matrices: XGBoost stores its binned data there, so further seeds skip the binning.
    """
    if model not in _FITTERS:
        raise ValueError(f"model must be one of {MODELS}")
    for name, sizes, n in (("training", gtr, len(ytr)), ("early-stopping", ges, len(yes))):
        if int(np.sum(sizes)) != n:
            raise ValueError(f"{name} group sizes do not add up to the number of rows")
    try:
        return _FITTERS[model](params, xtr, ytr, gtr, wtr, xes, yes, ges, predict, seed, threads, device, cache)
    except Exception as exc:  # noqa: BLE001
        if model == "xgb" and device != "cpu":
            log(f"GPU fit failed ({type(exc).__name__}: {str(exc).strip()[:300]}); repeating this fit on {threads} CPU threads")
            if cache is not None:
                cache.clear()
            fit = _fit_xgb(params, xtr, ytr, gtr, wtr, xes, yes, ges, predict, seed, threads, "cpu", cache)
            fit.note = f"GPU fit failed, trained on the CPU: {type(exc).__name__}"
            return fit
        raise

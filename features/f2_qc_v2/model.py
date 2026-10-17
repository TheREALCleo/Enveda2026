"""The cleavage-propensity model: learnt from library spectra, applied to candidates.

The probability that a slot (slots.py) is observed is modelled on the logit scale as a sum of two parts:

    logit P(observed) = logit q + f

    q   the chemistry-blind null: a logistic regression on a fixed basis of NULL_COLS (where the ion falls, how it
        forms, the acquisition and the local peak density). It is the chance of a peak at that place in that spectrum
        for an ion of that kind, whatever the structure.
    f   the chemistry: an XGBoost booster on CHEM_COLS (atoms and bond at the cut, the composition of both sides, h,
        sec, carrier, adduct class, instrument class), fitted on top of q (q's logit as the base margin). f is the
        log odds ratio that the candidate's chemistry adds over the null. It does not read the spectrum, so it is
        computed once per candidate and adduct class.

Training slots: every observed slot of a sampled spectrum and a fixed share (neg_rate) of the unobserved ones, weighted
1 / neg_rate, so probabilities are on the scale of all slots.

Leakage. A model must never have seen the true structure of a group it scores. `fold_exclusions` gives, for each fold
of the harness split, the metric keys of every query truth in that fold; the model for fold f is fitted on slots of
structures outside that set, and every group of fold f (both regimes) is scored with it. Excluding the whole fold is a
superset of the class2 rule (all rows of the truth) and of the class1_strict rule (the truth's own-source rows). For
the hidden test one model is fitted on every structure ("all").
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from features.f2_qc_v2 import slots as sl
from features.f2_qc_v2.events import events_from_smiles

HEAVY_COLS = ["precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev", "adduct",
              "instrument_type", "ionization_mode"]
# Chosen on the prototype slot table (12,000 structures, 10 % held out by structure; 2026-10-17): XGBoost depth 8 reached
# held-out log loss 0.0675 at 4.5 us per predicted row on one core, LightGBM 63 leaves 0.0679 at 15.8 us, LightGBM 31
# leaves 0.0700 at 12.2 us, XGBoost depth 6 0.0701 at 3.7 us; the null alone 0.0881.
XGB_PARAMS = dict(objective="binary:logistic", eta=0.1, max_depth=8, min_child_weight=50, subsample=0.8,
                  colsample_bytree=0.9, reg_lambda=1.0, tree_method="hist", base_score=0.5, seed=20261017)
ROUNDS = 150
MZ_KNOTS = (50.0, 100.0, 150.0, 200.0, 300.0, 400.0, 600.0)
MF_KNOTS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9)


# ----------------------------------------------------------------------------- the null basis
def null_design(N: np.ndarray) -> np.ndarray:
    """Fixed basis of NULL_COLS (columns in sl.NULL_COLS order) for the logistic null."""
    N = np.asarray(N, dtype=np.float64)
    etype, mfrac, h, sec, car, add, ce, instr, npk, dens, mz = (N[:, i] for i in range(len(sl.NULL_COLS)))
    ld, ln = np.log1p(dens), np.log1p(npk)
    cols = [ld, ld ** 2, ln, ln ** 2, ld * ln]
    cols += [np.maximum(0.0, mz - k) / 100.0 for k in MZ_KNOTS]
    cols += [np.maximum(0.0, mfrac - k) for k in MF_KNOTS]
    for e in (0, 1):
        for hh in (-2, -1, 0, 1, 2):
            if e == 0 and abs(hh) > 1:
                continue
            cols.append(((etype == e) & (h == hh)).astype(float))
    cols.append(sec)
    cols += [(car == c).astype(float) for c in range(4)]
    cols += [(add == a).astype(float) for a in range(8)]
    for i in range(3):
        cols.append((instr == i).astype(float))
        cols.append((instr == i) * ld)
    cem = np.isnan(ce)
    cev = np.where(cem, 0.0, ce) / 50.0
    cols += [cem.astype(float), cev, cev ** 2, cev * ld, cev * (mz / 500.0)]
    return np.stack(cols, 1).astype(np.float32)


# ----------------------------------------------------------------------------- slot tables from library spectra
def read_rows(train_path: str, rows: np.ndarray) -> pd.DataFrame:
    """The heavy columns of the given train.parquet rows, by row group."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(train_path)
    starts = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    parts = []
    for g in range(pf.num_row_groups):
        lo, hi = starts[g], starts[g + 1]
        sel = rows[(rows >= lo) & (rows < hi)]
        if len(sel) == 0:
            continue
        part = pf.read_row_group(g, columns=HEAVY_COLS).take(pa.array(sel - lo)).to_pandas()
        part["row"] = sel
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def slot_table(spectra: pd.DataFrame, smiles_of_row: dict, neg_rate: float, seed: int):
    """(X float32 [n, SLOT_COLS], y int8, w float32, row int64) for the given spectra (heavy columns + 'row')."""
    cache: dict = {}
    Xs, ys, ws, rs = [], [], [], []
    for rec in spectra.to_dict("records"):
        smi = smiles_of_row[rec["row"]]
        if smi not in cache:
            cache[smi] = events_from_smiles(smi)
        ev = cache[smi]
        if ev is None or ev.n_events == 0:
            continue
        sp = sl.prepare([rec])
        if not sp:
            continue
        s = sl.expand(ev, sp[0])
        if len(s.mz) == 0:
            continue
        rng = np.random.default_rng((seed * 1_000_003 + int(rec["row"])) % (2 ** 63))
        keep = s.y | (rng.random(len(s.y)) < neg_rate)
        Xs.append(s.X[keep])
        ys.append(s.y[keep].astype(np.int8))
        ws.append(np.where(s.y[keep], 1.0, 1.0 / neg_rate).astype(np.float32))
        rs.append(np.full(int(keep.sum()), rec["row"], dtype=np.int64))
    if not Xs:
        return (np.zeros((0, len(sl.SLOT_COLS)), np.float32), np.zeros(0, np.int8), np.zeros(0, np.float32),
                np.zeros(0, np.int64))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws), np.concatenate(rs)


def _slot_worker(args):
    train_path, rows, smiles_of_row, neg_rate, seed = args
    return slot_table(read_rows(train_path, rows), smiles_of_row, neg_rate, seed)


# ----------------------------------------------------------------------------- fitting and using the model
@dataclass
class Model:
    coef: np.ndarray           # null logistic coefficients over null_design columns
    intercept: float
    chem: object               # xgboost.Booster on CHEM_COLS, fitted on top of the null's logit (base_score 0.5)

    def null_logit(self, N: np.ndarray) -> np.ndarray:
        if len(N) == 0:
            return np.zeros(0)
        return null_design(N).astype(np.float64) @ self.coef + self.intercept

    def chem_logit(self, Xchem: np.ndarray) -> np.ndarray:
        """f for template rows (log odds ratio over the null)."""
        if len(Xchem) == 0:
            return np.zeros(0)
        return np.asarray(self.chem.inplace_predict(np.ascontiguousarray(Xchem, dtype=np.float32),
                                                    predict_type="margin"), dtype=np.float64)

    def predict_slots(self, X: np.ndarray):
        """(p, q) for rows in SLOT_COLS layout."""
        lq = self.null_logit(X[:, sl.NULL_IDX])
        lp = lq + self.chem_logit(X[:, sl.CHEM_IDX])
        return _sigmoid(lp), _sigmoid(lq)

    def save(self, d: Path, meta: dict) -> None:
        d.mkdir(parents=True, exist_ok=True)
        self.chem.save_model(str(d / "chem.json"))
        (d / "model.json").write_text(json.dumps(dict(meta, slot_cols=list(sl.SLOT_COLS), null_cols=list(sl.NULL_COLS),
                                                      chem_cols=list(sl.CHEM_COLS), null_coef=self.coef.tolist(),
                                                      null_intercept=float(self.intercept)), indent=2, default=str),
                                      encoding="utf-8")

    @staticmethod
    def load(d) -> "Model":
        import xgboost as xgb
        d = Path(d)
        meta = json.loads((d / "model.json").read_text(encoding="utf-8"))
        if meta.get("chem_cols") != list(sl.CHEM_COLS) or meta.get("null_cols") != list(sl.NULL_COLS):
            raise ValueError(f"{d}: model was fitted on different slot columns")
        booster = xgb.Booster()
        booster.load_model(str(d / "chem.json"))
        booster.set_param({"nthread": 1})
        return Model(np.asarray(meta["null_coef"], dtype=np.float64), float(meta["null_intercept"]), booster)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


NULL_MAX_ROWS = 2_000_000      # the null has 45 coefficients; a random subsample of this size fits it


def fit(X: np.ndarray, y: np.ndarray, w: np.ndarray, rounds: int = ROUNDS, threads: int = 2, params: dict | None = None,
        log=print, null_max_rows: int = NULL_MAX_ROWS, seed: int = 20261017) -> Model:
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    t0 = time.time()
    sub = np.arange(len(y))
    if len(sub) > null_max_rows:
        sub = np.sort(np.random.default_rng(seed).choice(len(y), null_max_rows, replace=False))
    lr = LogisticRegression(C=1.0, max_iter=500)
    lr.fit(null_design(X[sub][:, sl.NULL_IDX]), y[sub], sample_weight=w[sub])
    lq = np.concatenate([null_design(X[i:i + 1_000_000, sl.NULL_IDX]).astype(np.float64) @ lr.coef_[0]
                         for i in range(0, len(y), 1_000_000)]) + lr.intercept_[0]
    log(f"null: logistic on {len(sub):,} of {len(y):,} slots in {time.time() - t0:.0f} s")
    t0 = time.time()
    dtrain = xgb.DMatrix(X[:, sl.CHEM_IDX], label=y, weight=w, base_margin=lq, feature_names=list(sl.CHEM_COLS))
    booster = xgb.train(dict(params or XGB_PARAMS, nthread=threads), dtrain, num_boost_round=rounds)
    booster.set_param({"nthread": 1})
    log(f"chem: {rounds} rounds in {time.time() - t0:.0f} s")
    return Model(lr.coef_[0].astype(np.float64), float(lr.intercept_[0]), booster)


def evaluate(m: Model, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    p, q = m.predict_slots(X)
    return {"logloss_chem": wlogloss(y, p, w), "logloss_null": wlogloss(y, q, w), "auc_chem": wauc(y, p, w),
            "auc_null": wauc(y, q, w), "slots": int(len(y))}


def wlogloss(y, p, w):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / w.sum())


def wauc(y, p, w):
    o = np.argsort(p, kind="stable")
    y, w = y[o].astype(bool), w[o]
    cw_neg = np.cumsum(np.where(~y, w, 0.0))
    pos_w = w[y]
    return float((pos_w * cw_neg[y]).sum() / (pos_w.sum() * cw_neg[-1]))


def fold_exclusions(molecules: pd.DataFrame) -> dict:
    """fold -> set of metric keys of the query truths in that fold (harness split)."""
    return {int(f): set(g.metric_key) for f, g in molecules.groupby("fold")}

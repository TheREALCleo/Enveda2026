"""Part 1(c): add-one and remove-one effects of every set, paired bootstrap with Holm correction.

    python -I experiments/analysis/contrib.py --work <run>/experiments/main --out <dir> [--boot 10000]

Implements the rule pre-registered in experiments/ANALYSIS.md ("Decision rule"):

- per molecule, RR@25 averaged over the ablation seeds (11, 23, 37), with minus without;
- paired percentile bootstrap over molecules (--boot resamples), two-sided p from the bootstrap
  distribution with +1 smoothing, Holm across the sets of one protocol inside one (regime, panel);
- a seed-aware bootstrap beside it (molecules resampled, and the three seeds of each arm resampled
  independently), as a sensitivity check;
- the smallest effect the 45 clean natural products can detect (normal formula and simulation);
- one label per family.

It also records, for both arms of every comparison, how many fits stopped at the first boosting
rounds: those models are barely trained (see ANALYSIS.md, "Early stopping read ties as hits"), so
their comparisons do not measure what the protocol intends.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from experiments.analysis.common import FAMILIES, Timer, load_meta, parser, per_group_of, write_json  # noqa: E402

SEEDS = (11, 23, 37)
PANELS = ("np", "all", "np_dev")
CLEAN = ("np", "e180_xref", "e180")
UNDERTRAINED = 2          # a fit whose best iteration is at most this many rounds counts as untrained


def panel_mask(pg: pd.DataFrame, regime: str, panel: str) -> np.ndarray:
    r = pg.regime.to_numpy() == regime
    if panel == "all":
        return r & pg.stratum.isin(CLEAN).to_numpy()
    return r & (pg.stratum.to_numpy() == panel)


def boot(d: np.ndarray, n_boot: int, rng) -> np.ndarray:
    n = d.size
    out = np.empty(n_boot)
    step = max(1, int(2e7 // max(n, 1)))
    for i in range(0, n_boot, step):
        idx = rng.integers(0, n, size=(min(step, n_boot - i), n))
        out[i:i + idx.shape[0]] = d[idx].mean(axis=1)
    return out


def p_two_sided(means: np.ndarray) -> float:
    b = means.size
    lo = (np.sum(means <= 0) + 1) / (b + 1)
    hi = (np.sum(means >= 0) + 1) / (b + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def seed_boot(w: np.ndarray, o: np.ndarray, n_boot: int, rng) -> np.ndarray:
    """w, o: [molecules, seeds] reciprocal ranks of the two arms. Resample molecules and each arm's seeds."""
    n, s = w.shape
    out = np.empty(n_boot)
    step = max(1, int(1e7 // max(n * s, 1)))
    for i in range(0, n_boot, step):
        m = min(step, n_boot - i)
        idx = rng.integers(0, n, size=(m, n))
        wc = w[idx].mean(axis=1)                        # [m, seeds]: molecule-resampled mean per seed
        oc = o[idx].mean(axis=1)
        sw = rng.integers(0, s, size=(m, s))
        so = rng.integers(0, s, size=(m, s))
        out[i:i + m] = np.take_along_axis(wc, sw, 1).mean(1) - np.take_along_axis(oc, so, 1).mean(1)
    return out


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def mde_sim(d: np.ndarray, rng, start: float, alpha: float = 0.05, power: float = 0.8, reps: int = 200, n_boot: int = 1000) -> float:
    """Smallest shift of the centred differences at which a percentile bootstrap rejects 0 in `power` of samples."""
    centred = d - d.mean()
    n = d.size
    for delta in np.arange(max(0.005, round(start * 0.7, 3)), 0.6, 0.005):
        rej = 0
        for _ in range(reps):
            sample = centred[rng.integers(0, n, n)] + delta
            means = sample[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
            lo = np.quantile(means, alpha / 2)
            rej += lo > 0
        if rej / reps >= power:
            return float(delta)
    return float("nan")


def label_family(rows: pd.DataFrame, fam: str, use: str) -> dict:
    """Apply the pre-registered rule to one family in class2. use = 'holm' or 'raw'."""
    def r(protocol, panel):
        x = rows[(rows.protocol == protocol) & (rows.set == f"family:{fam}") & (rows.regime == "class2") & (rows.panel == panel)]
        return x.iloc[0]
    out = {}
    lo_np, lo_all = r("leave_one_out", "np"), r("leave_one_out", "all")
    ao_np, ao_all = r("add_one", "np"), r("add_one", "all")
    sig = (lambda x: x.p_holm < 0.05) if use == "holm" else (lambda x: x.ci_lo > 0 or x.ci_hi < 0)
    pos = [x for x in (lo_np, lo_all) if sig(x) and x.delta > 0]
    neg = [x for x in (lo_np, lo_all) if sig(x) and x.delta < 0]
    if pos:
        small = all(x.delta < 0.005 for x in pos)
        out["label"] = "contributes (below the noise floor)" if small else "contributes"
    elif neg:
        out["label"] = "harmful"
    elif ao_np.delta < 0.01 and ao_all.delta < 0.01:
        out["label"] = "useless"
    else:
        out["label"] = "redundant"
    return out


def main() -> int:
    ap = parser(__doc__)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--mde-reps", type=int, default=200)
    ap.add_argument("--seed-boot", type=int, default=2000)
    args = ap.parse_args()
    work, out, log = Path(args.work), Path(args.out), Timer()
    from experiments import config as cfgmod
    from experiments.ablate import build_plan
    cfg = cfgmod.load(None)
    plan = build_plan(cfg, "xgb", ["add_one", "leave_one_out", "cumulative"], ["families", "cross"])
    meta = load_meta(work, out)
    fits = {}
    for d in (work / "models").iterdir():
        info = json.loads((d / "info.json").read_text())
        f = pd.DataFrame(info["fits"].values())
        fits[d.name] = int(((f.best_iter <= UNDERTRAINED) & f.seed.isin(SEEDS)).sum())
    cache: dict = {}

    def pg(name):
        if name not in cache:
            cache[name] = per_group_of(work, name, meta, SEEDS)
        return cache[name]

    rng = np.random.default_rng(20261017)
    rows = []
    raw = {}
    for protocol in ("add_one", "leave_one_out", "cumulative"):
        log(f"{protocol}: {len(plan[protocol]['comparisons'])} comparisons")
        for label, feats, a, b in plan[protocol]["comparisons"]:
            A, B = pg(a), pg(b)
            j = A.merge(B, on="group_id", suffixes=("", "__b"))
            for regime in ("class2", "class1_strict"):
                for panel in PANELS:
                    m = panel_mask(j, regime, panel)
                    if m.sum() < 2:
                        continue
                    part = j[m]
                    d = (part.rr - part["rr__b"]).to_numpy()
                    means = boot(d, args.boot, rng)
                    w = part[[f"rr_s{s}" for s in SEEDS]].to_numpy()
                    o = part[[f"rr_s{s}__b" for s in SEEDS]].to_numpy()
                    smeans = seed_boot(w, o, args.seed_boot, rng)
                    raw[(protocol, label, regime, panel)] = d
                    rows.append({"protocol": protocol, "set": label, "n_features": len(feats), "regime": regime, "panel": panel,
                                 "n_molecules": int(m.sum()), "mrr_with": float(part.rr.mean()), "mrr_without": float(part["rr__b"].mean()),
                                 "delta": float(d.mean()), "ci_lo": float(np.quantile(means, 0.025)), "ci_hi": float(np.quantile(means, 0.975)),
                                 "p": p_two_sided(means), "sd_per_molecule": float(d.std(ddof=1)),
                                 "seed_ci_lo": float(np.quantile(smeans, 0.025)), "seed_ci_hi": float(np.quantile(smeans, 0.975)),
                                 "p_seed": p_two_sided(smeans),
                                 "seed_sd": float(np.std([np.mean(w[:, i] - o[:, i]) for i in range(len(SEEDS))], ddof=1)),
                                 "with": a, "without": b, "with_fits_untrained": fits.get(a, -1), "without_fits_untrained": fits.get(b, -1),
                                 "fits_per_arm": len(SEEDS) * 5})
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    t["p_seed_holm"] = np.nan
    for (protocol, regime, panel), idx in t.groupby(["protocol", "regime", "panel"]).groups.items():
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"].to_numpy())
        t.loc[idx, "p_seed_holm"] = holm(t.loc[idx, "p_seed"].to_numpy())
    t["arms_trained"] = (t.with_fits_untrained == 0) & (t.without_fits_untrained == 0)
    t.to_csv(out / "contrib.csv", index=False)

    log("smallest detectable effect on the 45 clean natural products")
    k = int(t[(t.protocol == "leave_one_out") & (t.regime == "class2") & (t.panel == "np")].shape[0])
    mde = []
    for fam in FAMILIES:
        for protocol in ("leave_one_out", "add_one"):
            key = (protocol, f"family:{fam}", "class2", "np")
            d = raw[key]
            sd = d.std(ddof=1)
            mde.append({"protocol": protocol, "set": f"family:{fam}", "n": d.size, "sd_per_molecule": sd,
                        "mde_normal_alpha05": (norm.ppf(0.975) + norm.ppf(0.8)) * sd / np.sqrt(d.size),
                        "mde_normal_holm_first_step": (norm.ppf(1 - 0.05 / (2 * k)) + norm.ppf(0.8)) * sd / np.sqrt(d.size),
                        "mde_simulated_alpha05": mde_sim(d, rng, (norm.ppf(0.975) + norm.ppf(0.8)) * sd / np.sqrt(d.size),
                                                         reps=args.mde_reps)})
            log(f"  {protocol} {fam}: sd {sd:.4f}, simulated {mde[-1]['mde_simulated_alpha05']:.3f}")
    mde = pd.DataFrame(mde)
    mde.to_csv(out / "mde.csv", index=False)

    labels = []
    for fam in FAMILIES:
        lh, lr = label_family(t, fam, "holm"), label_family(t, fam, "raw")
        sub = t[(t.set == f"family:{fam}") & (t.regime == "class2") & t.protocol.isin(["add_one", "leave_one_out"])]
        c1 = t[(t.set == f"family:{fam}") & (t.regime == "class1_strict") & (t.protocol == "leave_one_out")
               & t.panel.isin(["np", "all"]) & (t.p_holm < 0.05) & (t.delta > 0)]
        label = lh["label"]
        if label == "useless" and len(c1):
            label = "useless in class2 only"
        ao_untrained = sub[sub.protocol == "add_one"][["with_fits_untrained", "without_fits_untrained"]].max().max()
        labels.append({"family": fam, "label": label, "label_unadjusted": lr["label"], "borderline": lh["label"] != lr["label"],
                       "add_one_arms_untrained_fits_max": int(ao_untrained),
                       "remove_one_arms_untrained_fits_max": int(sub[sub.protocol == "leave_one_out"][["with_fits_untrained", "without_fits_untrained"]].max().max())})
    labels = pd.DataFrame(labels)
    labels.to_csv(out / "labels.csv", index=False)
    write_json(out / "contrib.json", {"boot": args.boot, "seeds": SEEDS, "holm_family_size": k,
                                      "labels": labels.to_dict("records")})
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 400)
    show = t[t.panel.isin(["np", "all"]) & (t.regime == "class2") & t.protocol.isin(["add_one", "leave_one_out"])]
    print(show[["protocol", "set", "panel", "n_molecules", "delta", "ci_lo", "ci_hi", "p", "p_holm", "seed_ci_lo", "seed_ci_hi",
                "p_seed_holm", "with_fits_untrained", "without_fits_untrained"]].round(4).to_string(index=False))
    print(mde.round(4).to_string(index=False))
    print(labels.to_string(index=False))
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

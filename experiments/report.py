"""Stage 10: gather every table as CSV and write one readable summary.

    python -m experiments report [--config FILE]

Writes <work>/report/: report.html (self-contained, plots inline as SVG) and a copy of every table as
CSV (experiment log, per-experiment summaries, class blends, model comparisons, ablation tables).
The page states for every number what it was scored on, and repeats the three things a reader must
not skip: pools are samples, so absolute MRR@25 is easier than a full PubChem window; the
natural-product panel is small; class-3 molecules score zero here by construction.

Nothing is computed here except the plots: run `evaluate` and `ablate` first.
"""
from __future__ import annotations

import argparse
import html
import shutil
import time

import numpy as np
import pandas as pd

from experiments import config as cfgmod
from experiments import util
from experiments.split import DEV_REASON, is_dev_stratum

# a verdict on a development-sample stratum starts with "gain", "worse" or "no" and is never green
COLORS = {"helps": "#1a7f37", "hurts": "#b42318", "flat": "#6b7280", "unclear": "#9a6700",
          "gain": "#9a6700", "worse": "#b42318", "no": "#6b7280"}
CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Arial,sans-serif;color:#1f2328;max-width:1180px;margin:24px auto;padding:0 16px}
h1{font-size:24px}h2{font-size:18px;margin-top:34px;border-bottom:1px solid #d0d7de;padding-bottom:4px}h3{font-size:15px;margin-top:22px}
table{border-collapse:collapse;margin:8px 0 14px;font-size:12.5px}th,td{border:1px solid #d0d7de;padding:3px 7px;text-align:right;white-space:nowrap}
.wrap{overflow-x:auto;max-width:100%}td.wide{white-space:normal;min-width:220px;max-width:380px;text-align:left}svg{max-width:100%;height:auto}
th{background:#f6f8fa}td.l,th.l{text-align:left}.note{background:#fff8c5;border:1px solid #d4a72c;padding:8px 12px;margin:10px 0}
.small{color:#57606a;font-size:12px}.helps{color:#1a7f37;font-weight:600}.hurts{color:#b42318;font-weight:600}
.unclear{color:#9a6700}.flat{color:#6b7280}.likely{font-style:italic}code{background:#f6f8fa;padding:1px 4px}
tr.dev td{background:#fff8ee;font-style:italic}.gain{color:#9a6700}.worse{color:#b42318}.no{color:#6b7280}
"""


def table_html(df: pd.DataFrame, digits: int = 4, left=(), max_rows: int = 400) -> str:
    if df is None or len(df) == 0:
        return "<p class='small'>(no rows)</p>"
    df = df.head(max_rows)
    # development-sample rows are tinted and explained under the table; the long note column is not repeated per row
    dev_rows = df.stratum.map(is_dev_stratum).to_numpy(bool) if "stratum" in df.columns else np.zeros(len(df), bool)
    df = df.drop(columns=["stratum_note"], errors="ignore")
    head = "".join(f"<th class='{'l' if c in left else ''}'>{html.escape(str(c))}</th>" for c in df.columns)
    body = []
    for is_dev, row in zip(dev_rows, df.itertuples(index=False)):
        cells = []
        for c, v in zip(df.columns, row):
            if isinstance(v, (float, np.floating)):
                text = "" if not np.isfinite(v) else (f"{v:.{digits}f}" if abs(v) < 1000 else f"{v:,.0f}")
            else:
                text = html.escape(str(v))
            cls = "l" if c in left else ""
            if c == "verdict":
                cls = (cls + " " + str(v).split(" ")[0]).strip()
            if c in ("caveat", "dependencies", "detail"):
                cls, text = "wide", ("" if text == "nan" else text)
            cells.append(f"<td class='{cls}'>{text}</td>")
        body.append(("<tr class='dev'>" if is_dev else "<tr>") + "".join(cells) + "</tr>")
    note = (f"<p class='small'><b>np_dev, e180_dev (tinted rows):</b> {html.escape(DEV_REASON)}. "
            "They are never part of the np, e180, e180_xref or all rows.</p>") if dev_rows.any() else ""
    return f"<div class='wrap'><table><tr>{head}</tr>{''.join(body)}</table></div>{note}"


def forest_svg(rows: pd.DataFrame, title: str, floor: float) -> str:
    """Differences with intervals, one line per set; the grey band is the noise floor."""
    rows = rows[np.isfinite(rows.delta)].reset_index(drop=True)
    if not len(rows):
        return ""
    lo = min(float(rows.ci_lo.min()), -floor * 1.5, float(rows.delta.min()))
    hi = max(float(rows.ci_hi.max()), floor * 1.5, float(rows.delta.max()))
    pad = (hi - lo) * 0.05 or 0.01
    lo, hi = lo - pad, hi + pad
    left, width, row_h = 330, 520, 17
    height = 46 + row_h * len(rows)
    x = lambda v: left + (v - lo) / (hi - lo) * width
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{left + width + 150}' height='{height}' font-family='Arial' font-size='11'>",
           f"<text x='4' y='14' font-size='12' font-weight='bold'>{html.escape(title)}</text>",
           f"<rect x='{x(-floor):.1f}' y='24' width='{x(floor) - x(-floor):.1f}' height='{row_h * len(rows)}' fill='#eaeef2'/>",
           f"<line x1='{x(0):.1f}' y1='22' x2='{x(0):.1f}' y2='{24 + row_h * len(rows)}' stroke='#57606a'/>"]
    for i, r in enumerate(rows.itertuples()):
        y = 24 + row_h * i + row_h / 2
        color = COLORS.get(str(r.verdict).split(" ")[0], "#6b7280")
        label = html.escape(str(r.set)[:52])
        out.append(f"<text x='{left - 8}' y='{y + 4:.1f}' text-anchor='end'>{label}</text>")
        if np.isfinite(r.ci_lo) and np.isfinite(r.ci_hi):
            out.append(f"<line x1='{x(r.ci_lo):.1f}' y1='{y:.1f}' x2='{x(r.ci_hi):.1f}' y2='{y:.1f}' stroke='{color}' stroke-width='2'/>")
        out.append(f"<circle cx='{x(r.delta):.1f}' cy='{y:.1f}' r='3.2' fill='{color}'/>")
        out.append(f"<text x='{left + width + 8}' y='{y + 4:.1f}' fill='{color}'>{r.delta:+.4f} {html.escape(str(r.verdict))}</text>")
    for tick in np.linspace(lo, hi, 5):
        out.append(f"<text x='{x(tick):.1f}' y='{height - 4}' text-anchor='middle' fill='#57606a'>{tick:+.3f}</text>")
    out.append("</svg>")
    return "".join(out)


def bars_svg(rows: pd.DataFrame, title: str) -> str:
    """MRR@25 with intervals per panel (regime, stratum) for one experiment."""
    if rows is None or not len(rows):
        return ""
    left, width, row_h = 230, 420, 20
    height = 40 + row_h * len(rows)
    x = lambda v: left + float(np.clip(v, 0, 1)) * width
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{left + width + 190}' height='{height}' font-family='Arial' font-size='11'>",
           f"<text x='4' y='14' font-size='12' font-weight='bold'>{html.escape(title)}</text>"]
    for i, r in enumerate(rows.itertuples()):
        y = 24 + row_h * i
        color = "#0969da" if r.regime == "class2" else "#8250df"
        out.append(f"<text x='{left - 8}' y='{y + 13}' text-anchor='end'>{r.regime} / {r.stratum} (n={r.n_molecules})</text>")
        out.append(f"<rect x='{left}' y='{y + 3}' width='{x(r.mrr25) - left:.1f}' height='{row_h - 7}' fill='{color}' opacity='0.75'/>")
        if np.isfinite(r.ci_lo):
            out.append(f"<line x1='{x(r.ci_lo):.1f}' y1='{y + 9.5}' x2='{x(r.ci_hi):.1f}' y2='{y + 9.5}' stroke='#1f2328' stroke-width='1.5'/>")
        out.append(f"<text x='{left + width + 8}' y='{y + 13}'>{r.mrr25:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]</text>")
    out.append("</svg>")
    return "".join(out)


def _kv(d: dict, keys) -> str:
    return "<table>" + "".join(f"<tr><th class='l'>{html.escape(str(k))}</th><td class='l'>{html.escape(str(d.get(k)))}</td></tr>"
                               for k in keys if k in d) + "</table>"


def run(cfg) -> str:
    t0 = time.time()
    paths = cfgmod.Paths(cfg)
    out = paths.stage("report")
    env = util.env_record(paths)
    ecfg = cfg["evaluate"]
    floor = float(ecfg["noise_floor"])
    parts = [f"<html><head><meta charset='utf-8'><title>Feature experiments: {html.escape(str(cfg['run_name']))}</title>"
             f"<style>{CSS}</style></head><body>",
             f"<h1>Feature experiments: {html.escape(str(cfg['run_name']))}</h1>",
             f"<p class='small'>Written {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} from {html.escape(str(paths.work))}. "
             "Every MRR@25 on this page is molecule-level, keyed with the official metric key, and scored on molecules "
             "the model did not train on or stop on.</p>",
             "<div class='note'><b>Read these first.</b><br>"
             "1. Candidate pools are samples of the mass window (pool sizes are in the pools section), so <code>mrr25</code> is "
             "easier than ranking against all of PubChem. <code>mrr25_window_est</code> extrapolates each rank to the "
             "whole window; it is an estimate, and it is the number closer to what a leaderboard would see.<br>"
             "2. Only 45 natural-product structures are outside the development sample. Natural-product rows have wide "
             "intervals; a row marked <i>too few molecules</i> or <i>unclear</i> is not evidence either way.<br>"
             f"3. A difference counts only if its interval excludes zero, it reaches {floor} (one of 400 test molecules is "
             "worth 0.0025; retraining alone moves a ranker by up to 0.007 per the forum) and it exceeds twice its seed spread.<br>"
             "4. Class-3 molecules (in no database) score zero here by construction; the blend tables say what that does.<br>"
             "5. Rows for the strata <code>np_dev</code> and <code>e180_dev</code> are the 400 development-sample molecules: "
             "the feature families chose their matching settings and pruned their features using diagnostics on these "
             "molecules, though no model was ever fitted to them. They are scored out of fold like the others but never "
             "pooled into <code>np</code>, <code>e180</code>, <code>e180_xref</code> or <code>all</code>. A gain seen only on a "
             "<code>_dev</code> stratum is an upper bound; no gain even there is good evidence that a set does not help.</div>"]

    # --- provenance
    parts.append("<h2>Environment and data</h2>")
    v = env.get("versions", {})
    parts.append(_kv({"machine": f"{env.get('processor')} / {env.get('cores_physical')} cores / {env.get('ram_gb')} GB",
                      "gpu": (env.get("gpu") or {}).get("name") or (env.get("gpu") or {}).get("reason", "not recorded (run doctor)"),
                      "gpu training": ("works" if (env.get("gpu_probe") or {}).get("ok") else
                                       "not available: " + str((env.get("gpu_probe") or {}).get("reason", "not recorded (run doctor)"))),
                      "dependencies": util.dependencies_string(env), "doctor ran": env.get("doctor_ran"),
                      "train.parquet": ((env.get("data") or {}).get("train.parquet") or {}).get("sha256")
                      or "not hashed (run `python -m experiments doctor` without --quick)",
                      "config hash": cfgmod.config_hash(cfg), "seed": cfg.get("seed")},
                     ["machine", "gpu", "gpu training", "dependencies", "doctor ran", "train.parquet", "config hash", "seed"]))
    del v
    split = util.read_json(paths.work / "split" / "summary.json")
    if split:
        parts.append("<h2>Split</h2>")
        rows = [dict(stratum=s, **{f"fold {f}": n for f, n in d.items()}) for s, d in split["by_stratum_and_fold"].items()]
        d = split.get("development_sample") or {}
        parts.append(f"<p>Development sample (<code>split.dev_sample: {html.escape(str(split.get('dev_sample_mode')))}</code>): "
                     f"{d.get('molecules')} molecules in the strata np_dev and e180_dev, {d.get('scored_out_of_fold')} scored out "
                     f"of fold and reported apart, {d.get('train_only')} train-only, {d.get('in_holdout')} in the holdout.</p>")
        parts.append(f"<p>{split['molecules']:,} pseudo-molecules, {split['spectra']:,} spectra; spectra per molecule median "
                     f"{split['spectra_per_molecule']['median']:g}, mean {split['spectra_per_molecule']['mean']}, max "
                     f"{split['spectra_per_molecule']['max']}. Folds by {html.escape(str(split['group_by']))}; fold -1 is the "
                     "train-only development sample, fold 0 the final holdout. Split id "
                     f"<code>{html.escape(str(split.get('split_id')))}</code>.</p>")
        parts.append(table_html(pd.DataFrame(rows).fillna(0), left=("stratum",)))
        parts.append("<h3>Murcko scaffolds of evaluated molecules</h3>")
        scaf = pd.DataFrame(split["scaffolds_of_evaluated_molecules"])
        order = ["stratum", "role", "n", "shares_scaffold_with_training_queries", "scaffold_elsewhere_in_train_file", "acyclic"]
        parts.append(table_html(scaf[[c for c in order if c in scaf.columns]], left=("stratum", "role")))
    pools = util.read_json(paths.work / "pools" / "stage.json")
    if pools:
        parts.append("<h2>Candidate pools</h2>")
        parts.append(f"<p>{pools['pairs']:,} candidates for {pools['molecules']:,} molecules. Pool size 10/50/90%: "
                     f"{list(pools['pool_size_quantiles'].values())}. Decoys by tier: {html.escape(str(pools['decoys_by_tier']))}. "
                     f"{100 * (pools.get('decoy_share_with_reference_spectra') or 0):.1f}% of decoys have reference spectra. "
                     f"Same-formula decoys per pool 10/50/90%: {list(pools['same_formula_decoys_quantiles'].values())}. "
                     f"Truth inside the mass window for {100 * pools['truth_in_window']:.1f}% of molecules. "
                     f"Window sizes 10/50/90%: {html.escape(str(pools['window_size_quantiles']))}. "
                     f"Dropped after keying: {html.escape(str(pools.get('dropped_after_keying')))}.</p>")
        idx = pools.get("index") or {}
        parts.append(table_html(pd.DataFrame([{"index": k, "records": d.get("records"), **(d.get("counts") or {})}
                                              for k, d in idx.items()]), left=("index",)))
    feats = util.read_json(paths.work / "features" / "meta.json")
    if feats:
        eo = feats.get("electron_offset", {})
        parts.append("<h2>Features</h2>")
        parts.append(f"<p>{feats['pairs']:,} pair rows in {feats['groups']:,} (molecule, regime) groups: "
                     f"{html.escape(str(feats['groups_by_regime']))}. Electron-mass offset passed to every chunk: "
                     f"<b>{eo.get('used')}</b> ({html.escape(str(eo.get('how')))}; gap {eo.get('gap_mda')} mDa over {eo.get('n')} "
                     f"molecules). Tolerance {html.escape(str(feats.get('tolerance')))}. "
                     f"Last build: {html.escape(str(feats.get('this_run') or feats.get('last_build') or {}))}.</p>")

    # --- experiments
    log_path = paths.work / "experiments.csv"
    if log_path.exists():
        log = pd.read_csv(log_path)
        shutil.copyfile(log_path, out / "experiments.csv")
        parts.append("<h2>Experiment log</h2><p class='small'>One row per evaluated experiment (AGENTS.md: data version, split, "
                     "seeds, dependencies, runtime, molecule-level MRR@25). Full table in experiments.csv.</p>")
        show = [c for c in ("experiment", "scored_on", "model", "dev_sample", "n_features", "seeds", "device", "train_runtime_s",
                            "mrr25_class2_all", "mrr25_class2_np", "mrr25_class1_strict_all", "mrr25_class1_strict_np",
                            "mrr25_class2_np_dev", "mrr25_class1_strict_np_dev") if c in log.columns]
        parts.append(table_html(log[show], left=("experiment", "scored_on", "model", "dev_sample", "seeds", "device")))
        if any(c.endswith("_dev") for c in show):
            parts.append(f"<p class='small'><b>Columns ending in np_dev:</b> {html.escape(DEV_REASON)}. "
                         "They are never part of the np or all columns.</p>")
    ev = paths.work / "eval"
    if ev.exists():
        for d in sorted(p for p in ev.iterdir() if p.is_dir() and (p / "summary.csv").exists()):
            s = pd.read_csv(d / "summary.csv")
            s.to_csv(out / f"summary__{d.name}.csv", index=False)
            final = d.name.endswith("__final")
            parts.append(f"<h2>{'FINAL HOLDOUT: ' if final else ''}{html.escape(d.name)}</h2>")
            parts.append(bars_svg(s, f"MRR@25 inside the pool, {'final holdout' if final else 'out of fold'}"))
            parts.append(table_html(s, left=("regime", "stratum")))
            if (d / "by_scaffold.csv").exists():
                sc = pd.read_csv(d / "by_scaffold.csv")
                sc.to_csv(out / f"by_scaffold__{d.name}.csv", index=False)
                parts.append("<h3>By Murcko scaffold</h3><p class='small'>Whether another query with the molecule's scaffold "
                             "was in a fold its model trained or stopped on, and whether the rest of train.parquet has it.</p>")
                parts.append(table_html(sc[sc.stratum == "all"], left=("regime", "stratum", "scaffold")))
            if (d / "blend.csv").exists():
                b = pd.read_csv(d / "blend.csv")
                b.to_csv(out / f"blend__{d.name}.csv", index=False)
                parts.append("<h3>Blend at assumed class shares</h3><p class='small'>blended = s1 x MRR(class1_strict) + "
                             "(1 - s1 - s3) x MRR(class2), on molecules scored in both regimes. Class 3 scores 0 by construction.</p>")
                parts.append(table_html(b, left=("stratum",)))
        for f in sorted(ev.glob("compare__*.csv")):
            c = pd.read_csv(f)
            shutil.copyfile(f, out / f.name)
            parts.append(f"<h2>Comparison: {html.escape(str(c.a.iloc[0]))} minus {html.escape(str(c.b.iloc[0]))}</h2>")
            parts.append(table_html(c.drop(columns=["a", "b"]), left=("regime", "stratum", "verdict")))
    ab = paths.work / "ablate"
    holdout = util.read_json(paths.work / "holdout_log.json", []) or []
    if ab.exists():
        titles = {"add_one": "each set added to the small base", "leave_one_out": "each set left out of the full model",
                  "cumulative": "cumulative, cheap to expensive", "views": "within-molecule views"}
        for mdir in sorted(p for p in ab.iterdir() if p.is_dir()):
            for f in sorted(mdir.glob("*.csv")):
                t = pd.read_csv(f)
                if not len(t):
                    continue
                shutil.copyfile(f, out / f"ablate__{mdir.name}__{f.name}")
                proto = f.stem.replace("_quick", "")
                quick = " (QUICK run: first look only)" if f.stem.endswith("_quick") else ""
                parts.append(f"<h2>Ablation, {html.escape(mdir.name)}: {titles.get(proto, proto)}{quick}</h2>")
                parts.append(f"<p class='small'>Seeds {html.escape(str(t.seeds.iloc[0]))}, scored folds "
                             f"{html.escape(str(t.scored_folds.iloc[0]))}. Positive delta: the set helps. Grey band: the noise floor.</p>")
                for regime, stratum in (("class2", "all"), ("class2", "np"), ("class1_strict", "all"), ("class1_strict", "np"),
                                        ("class2", "np_dev"), ("class1_strict", "np_dev")):
                    sub = t[(t.regime == regime) & (t.stratum == stratum)]
                    if len(sub):
                        tuned = " - DEVELOPMENT SAMPLE, tuned-on: a gain here is an upper bound" if is_dev_stratum(stratum) else ""
                        parts.append(forest_svg(sub, f"{regime} / {stratum} (n = {int(sub.n_molecules.iloc[0])} molecules){tuned}",
                                                floor))
                cols = [c for c in ("set", "n_features_in_set", "regime", "stratum", "n_molecules", "mrr25_with", "mrr25_without",
                                    "delta", "ci_lo", "ci_hi", "seed_sd", "delta_isomer", "delta_window_est",
                                    "test_molecules_equiv", "verdict", "caveat", "stratum_note") if c in t.columns]
                parts.append(table_html(t[cols], left=("set", "regime", "stratum", "verdict", "caveat")))
    parts.append(f"<h2>Holdout use</h2><p>The final holdout has been scored {len(holdout)} time(s) in this work directory"
                 + (": " + html.escape(", ".join(f"{h['experiment']} at {h['utc']}" for h in holdout)) if holdout else "")
                 + ". It is meant to be scored once, after every choice is frozen.</p></body></html>")
    (out / "report.html").write_text("\n".join(p for p in parts if p), encoding="utf-8")
    util.write_stage(paths, "report", cfg, t0, files=sorted(p.name for p in out.iterdir()))
    util.log(f"report: {out / 'report.html'} and {len(list(out.glob('*.csv')))} CSV tables")
    return str(out / "report.html")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m experiments report", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML merged over experiments/default.yaml")
    args = ap.parse_args(argv)
    run(cfgmod.load(args.config))
    return 0

"""Feature sets come from the ledger and the ablation plan counts what it will train."""
import pytest

from experiments import config as cfgmod
from experiments import sets
from experiments.ablate import PROTOCOLS, build_plan, caveat, count_fits
from experiments.features import feature_names


def test_sets_cover_the_ledger():
    s = sets.all_sets()
    assert len(s["all"]) == 426 and set(s["all"]) == set(feature_names())
    fam = [f for name in s if name.startswith("family:") for f in s[name]]
    grp = [f for name in s if name.startswith("group:") for f in s[name]]
    assert sorted(fam) == sorted(s["all"]) and sorted(grp) == sorted(s["all"])      # both are partitions
    assert sum(name.startswith("group:") for name in s) == 44
    assert [len(s[f"family:{f}"]) for f in sets.FAMILIES] == [71, 68, 69, 35, 81, 102]


def test_cross_cutting_sets():
    s = sets.all_sets()
    assert set(s["x:priors"]) == sets.PRIORS_EXPECTED and len(s["x:priors"]) == 7           # ledger item 11
    assert len(s["x:needs_library"]) == 106 and len(s["x:label_free"]) == 320
    assert set(s["x:needs_library"]) == set(s["family:f5_pl"]) | set(s["group:f3_cs.prior"])
    assert [len(s[f"x:level_{k}"]) for k in ("molecule", "candidate", "pair")] == [139, 69, 218]
    form, struct = set(s["x:formula_level"]), set(s["x:structure_level"])
    assert not form & struct and form | struct == set(s["x:level_candidate"]) | set(s["x:level_pair"])
    pm_formula = {f for f in form if f.startswith("pm_")}
    assert len(pm_formula) == 43                                                            # the list in features/f4_pm/REPORT.md
    assert {"pm_ad_ion_impossible", "pm_ev_loss_formula_conflict", "pm_ev_ion_formula_conflict", "pm_ev_floor_deficit",
            "pm_pool_formula_share", "pm_mass_abs_z", "pm_iso_heavy_match", "pm_fx_soft_share"} <= pm_formula
    assert set(s["x:interface_agreement"]) == set(s["family:f4_pm"]) - pm_formula
    assert all(f.startswith(("pm_ev_", "pm_ad_")) for f in s["x:interface_agreement"])
    assert not any(f.startswith("cf_") for f in form) and all(f in form for f in s["group:f3_cs.formula"])


def test_selection_and_unions():
    assert sets.select(["families"]) == [f"family:{f}" for f in sets.FAMILIES]
    assert len(sets.select(["families", "cross"])) == 16 and len(sets.select(["families", "cross", "groups"])) == 60
    assert sets.select(["x:priors", "families", "x:priors"])[0] == "x:priors"
    base = sets.features_of(["group:f4_pm.mass", "group:f4_pm.isotope"])
    assert len(base) == 12 and all(f.startswith(("pm_mass_", "pm_iso_")) for f in base)
    with pytest.raises(KeyError):
        sets.select(["no such set"])
    with pytest.raises(KeyError):
        sets.features_of("no such set")


def test_cumulative_steps_partition_the_features_from_cheap_to_expensive():
    steps = sets.cumulative_steps()
    flat = [f for _, feats in steps for f in feats]
    assert len(steps) == 10 and sorted(flat) == sorted(sets.all_sets()["all"]) and len(set(flat)) == 426
    assert steps[0][1] == sets.features_of(["group:f4_pm.mass", "group:f4_pm.isotope"])
    assert steps[-1][1] == sets.all_sets()["group:f3_cs.prior"]                              # the 30 ms column comes last
    assert all(not f.startswith(("pl_", "cs_prior_")) for _, feats in steps[:7] for f in feats)   # no library before step 8


def test_plan_counts():
    cfg = cfgmod.load()
    plan = build_plan(cfg, "xgb", list(PROTOCOLS), ["families", "cross"])
    counts = count_fits(plan, n_folds=5, n_seeds=3)
    assert counts["total_fits"] == 660
    assert counts["add_one"]["comparisons"] == 16 and counts["leave_one_out"]["comparisons"] == 16
    assert counts["cumulative"]["comparisons"] == 9 and counts["views"]["new_experiments"] == 1    # the full model is shared
    assert "full-xgb" in plan["leave_one_out"]["experiments"] and "full-xgb" in plan["cumulative"]["experiments"]
    quick = count_fits(build_plan(cfg, "lgb", list(PROTOCOLS), ["families"]), n_folds=2, n_seeds=1)
    assert quick["total_fits"] == 48
    big = count_fits(build_plan(cfg, "xgb", list(PROTOCOLS), ["families", "cross", "groups"]), 5, 3)
    assert big["total_fits"] == 1950


def test_plan_feature_lists_are_what_the_protocol_says():
    cfg = cfgmod.load()
    plan = build_plan(cfg, "xgb", list(PROTOCOLS), ["families", "x:priors"])
    all_feats = sets.features_of("all")
    base = set(sets.features_of(list(cfg["ablate"]["base"])))
    label, feats, with_name, without_name = [c for c in plan["add_one"]["comparisons"] if c[0] == "family:f3_cf"][0]
    assert set(plan["add_one"]["experiments"][with_name][0]) == base | set(feats) and without_name == "ab-base-xgb"
    label, feats, with_name, without_name = [c for c in plan["leave_one_out"]["comparisons"] if c[0] == "x:priors"][0]
    assert with_name == "full-xgb" and set(plan["leave_one_out"]["experiments"][without_name][0]) == set(all_feats) - sets.PRIORS_EXPECTED
    cum = plan["cumulative"]["experiments"]
    sizes = [len(v[0]) for v in cum.values()]
    assert sizes == sorted(sizes) and sizes[0] == 12 and sizes[-1] == 426
    assert plan["views"]["experiments"]["full-xgb-views"][1] == ["z", "pct", "gap"]
    for p in plan.values():                                            # every experiment keeps ledger order
        for feats, _ in p["experiments"].values():
            assert feats == [f for f in all_feats if f in set(feats)]


def test_caveats_flag_what_the_reports_warn_about():
    assert "carriers" in caveat(["pm_ev_agree_total"]) and "priors" in caveat(["cs_prior_max_tanimoto"])
    assert "pool" in caveat(["cf_exp_idf"]) and caveat(["cf_sc_metfrag"]) == ""

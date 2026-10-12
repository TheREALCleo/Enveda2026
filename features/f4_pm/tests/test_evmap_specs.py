from collections import Counter

import pytest

from features.common import sample, vocab
from features.f4_pm import compute as C
from features.f4_pm import evmap
from features.f4_pm.specs import SPECS


def test_vocab_map_matches_evmap():
    assert vocab.EVIDENCE_TO_SUBSTRUCTURE == evmap.as_vocab_map()


def test_entries_use_known_ids_and_sane_weights():
    for key, ent in evmap.ENTRIES.items():
        kind, _, ident = key.partition("_")
        assert (kind == "nl" and ident in vocab.NEUTRAL_LOSSES) or (kind == "ion" and ident in vocab.DIAGNOSTIC_IONS), key
        for sub in ent.producers + ent.also:
            assert sub in vocab.SUBSTRUCTURES, (key, sub)
        assert ent.producers and 0 < ent.w_agree <= 1 and 0 < ent.w_conflict <= 1
        assert ent.mode in ("any", "all") and ent.min_count >= 1 and ent.also_min >= 1
        assert not set(ent.producers) & set(ent.also), key
    for key, ent in evmap.DEFAULT_ENTRIES.items():    # the hand-set defaults never trust a conflict more than an agreement
        assert ent.w_conflict <= ent.w_agree, key


def test_measured_weights_change_weights_only():
    from features.f4_pm.measured_weights import WEIGHTS
    assert set(evmap.ENTRIES) == set(evmap.DEFAULT_ENTRIES)
    assert set(WEIGHTS) <= set(evmap.DEFAULT_ENTRIES)
    for key, ent in evmap.ENTRIES.items():
        base = evmap.DEFAULT_ENTRIES[key]
        assert (ent.producers, ent.also, ent.min_count, ent.also_min, ent.mode) == \
               (base.producers, base.also, base.min_count, base.also_min, base.mode)
        if evmap.USE_MEASURED_WEIGHTS and key in WEIGHTS:
            assert (ent.w_agree, ent.w_conflict) == tuple(WEIGHTS[key][:2])
            assert WEIGHTS[key][2] in ("tims", "hr") and WEIGHTS[key][3] >= 20
        else:
            assert (ent.w_agree, ent.w_conflict) == (base.w_agree, base.w_conflict)
    plain = evmap._apply_measured({"nl_hexose": evmap.DEFAULT_ENTRIES["nl_hexose"]})
    assert plain["nl_hexose"].producers == ("hexoside_o",)


def test_every_entry_is_in_exactly_one_chemistry():
    used = Counter(k for c in evmap.CHEMISTRIES for k in c.keys)
    assert set(used) == set(evmap.ENTRIES)
    assert max(used.values()) == 1


def test_specs_are_valid_and_consistent_with_compute():
    names = [s.name for s in SPECS]
    assert len(names) == len(set(names))
    assert not [p for s in SPECS for p in s.problems()]
    live = [s.name for s in SPECS if s.status != "dropped"]
    assert live == C.FEATURE_NAMES
    assert len(C.RANKER_FEATURES) <= 105
    for c in evmap.CHEMISTRIES:
        assert (f"pm_ev_{c.name}_net" in live) == c.net_col
        assert (f"pm_ev_{c.name}_miss" in live) == c.miss_col
    assert not set(evmap.RETIRED) & set(live)


def test_runs_on_the_placeholder_test_file():
    try:
        test = sample.load_test_placeholder()
    except Exception:
        pytest.skip("placeholder test.parquet not available")
    test = test[test.molecule_id.isin(test.molecule_id.unique()[:5])]
    rows = []
    for mid in test.molecule_id.unique():
        rows += [(mid, "AAAAAAAAAAAAAA", "CCO"), (mid, "BBBBBBBBBBBBBB", "O=C(O)c1ccccc1O"), (mid, "CCCCCCCCCCCCCC", "bad")]
    import pandas as pd
    pairs = pd.DataFrame(rows, columns=["molecule_id", "cand_key", "smiles"])
    out = C.compute(test, pairs)
    assert out.shape == (len(pairs), len(C.FEATURE_NAMES))
    assert out.pm_mass_ppm_raw.notna().sum() == 2 * test.molecule_id.nunique()

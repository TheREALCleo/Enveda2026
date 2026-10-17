"""Known-answer, invariance and leakage tests for f1_qa_v2. Run from the repo root:

    python -m pytest features/f1_qa_v2 -q
"""
import random

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from features.common import chem
from features.f1_qa_v2 import events as evm
from features.f1_qa_v2 import observe as obs
from features.f1_qa_v2.compute import EXTRA_NAMES, FEATURE_NAMES, Scorer, compute
from features.f1_qa_v2.tables import Tables, assemble

Q3G = "OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O"       # quercetin 3-O-glucoside
Q7G = "OCC1OC(Oc2cc(O)c3c(c2)oc(-c2ccc(O)c(O)c2)c(O)c3=O)C(O)C(O)C1O"     # quercetin 7-O-glucoside (isomer)
M = chem.formula_mass("C21H20O12")
E = chem.ELECTRON
Y0_POS = chem.formula_mass("C15H11O7") - E        # 303.0499 aglycone + 2H, protonated
B_POS = chem.formula_mass("C6H11O5") - E          # 163.0601 glucosyl oxonium


def row(mid, mzs, ints, adduct="[M+H]+", mode="positive", ce=(20.0,), precursor=None):
    if precursor is None:
        precursor = chem.ion_mz(M, adduct)
    return dict(molecule_id=mid, spectrum_id=f"{mid}_{adduct}_{ce}", ms2_mzs=list(mzs),
                ms2_normalized_intensities=list(ints), base_peak_intensity=1e5, adduct=adduct,
                ionization_mode=mode, instrument_type="timsTOF", precursor_mz=precursor,
                collision_energy_orig=str(ce), collision_energy_ev=None if ce is None else list(ce),
                collision_energy_orig_units="eV")


def ev_multiset(ev):
    return sorted(zip(ev.fine, np.round(np.minimum(ev.m_a, ev.m_b), 4).tolist()))


# ---------------------------------------------------------------- events
def test_glycosidic_event_and_pieces():
    ev = evm.events_of_smiles(Q3G)
    assert ev is not None and ev.n > 10
    assert abs(ev.mass - M) < 1e-6
    pieces = {(round(min(a, b), 4), round(max(a, b), 4)) for a, b in zip(ev.m_a, ev.m_b)}
    assert (round(chem.formula_mass("C6H11O5"), 4), round(chem.formula_mass("C15H9O7"), 4)) in pieces
    assert np.allclose(ev.m_a + ev.m_b, M)
    assert set(ev.nb.tolist()) <= {1, 2}


def test_events_do_not_depend_on_atom_order():
    m = Chem.MolFromSmiles(Q3G)
    rng = random.Random(3)
    base = ev_multiset(evm.events_of_mol(m))
    for _ in range(3):
        order = list(range(m.GetNumAtoms()))
        rng.shuffle(order)
        shuffled = Chem.RenumberAtoms(m, order)
        assert ev_multiset(evm.events_of_mol(shuffled)) == base


def test_positional_isomers_share_types_but_not_pieces():
    # 3-O- and 7-O-glucosides have the same local bond types; what tells them apart is which piece masses
    # those bonds produce (the C-ring openings carry the sugar or not)
    a, b = evm.events_of_smiles(Q3G), evm.events_of_smiles(Q7G)
    assert abs(a.mass - b.mass) < 1e-9
    assert sorted(a.fine) == sorted(b.fine)
    assert ev_multiset(a) != ev_multiset(b)


def test_bad_smiles_and_tiny_molecules():
    assert evm.events_of_smiles("not a smiles") is None
    assert evm.events_of_smiles("") is None
    assert evm.events_of_smiles("C").n == 0


# ---------------------------------------------------------------- observe
def test_outcomes_known_answer():
    sp = obs.spec_from_row([B_POS, Y0_POS, 250.0], [0.05, 1.0, 0.5], chem.ion_mz(M, "[M+H]+"), "[M+H]+",
                           "positive", [20.0])
    assert sp.cond == obs.cond_index("low", "pos")
    ev = evm.events_of_smiles(Q3G)
    oc, inten = obs.outcomes(ev, sp)
    lo, hi = np.minimum(ev.m_a, ev.m_b), np.maximum(ev.m_a, ev.m_b)
    gly = np.flatnonzero((np.abs(lo - chem.formula_mass("C6H11O5")) < 1e-3) & (ev.nb == 1))
    assert gly.size == 1
    assert oc[gly[0]] == 2 and inten[gly[0]] == pytest.approx(1.0)
    assert oc.dtype == np.int8 and set(np.unique(oc).tolist()) <= {0, 1, 2}


def test_negative_mode_and_empty_spectrum():
    ev = evm.events_of_smiles(Q3G)
    sp = obs.spec_from_row([], [], chem.ion_mz(M, "[M-H]-"), "[M-H]-", "negative", [40.0])
    assert sp is None
    sp = obs.spec_from_row([chem.formula_mass("C15H9O7") + E], [1.0], chem.ion_mz(M, "[M-H]-"), "[M-H]-",
                           "negative", [40.0])
    assert sp.cls == "neg" and sp.cond == obs.cond_index("mid", "neg")
    oc, _ = obs.outcomes(ev, sp)
    assert oc.max() == 2


def test_bands_and_merged():
    assert obs.band_of([20.0]) == "low" and obs.band_of([35.0]) == "mid" and obs.band_of([80.0]) == "high"
    assert obs.band_of([20.0, 50.0]) == "merged" and obs.band_of([]) == "mid"
    df = pd.DataFrame([row("m", [Y0_POS], [1.0], ce=(20.0,)), row("m", [Y0_POS], [1.0], ce=(40.0,)),
                       row("m", [Y0_POS], [1.0], ce=(20.0, 40.0))])
    assert len(obs.prepare(df)) == 2          # merged spectrum covered by its singles is dropped


def test_survival():
    prec = chem.ion_mz(M, "[M+H]+")
    sp = obs.spec_from_row([Y0_POS, prec], [1.0, 1.0], prec, "[M+H]+", "positive", [20.0])
    assert sp.survival == pytest.approx(0.5)
    assert prec not in sp.mz


# ---------------------------------------------------------------- tables
def _part(records):
    """records: list of (S key, events, spec) -> a worker partial as fit_tables makes it (decoy = same events)."""
    fine_local, coarse_of, acc = {}, [], {"true": {}, "decoy": {}}
    for key, ev, sp in records:
        oc, _ = obs.outcomes(ev, sp)
        for kind in ("true", "decoy"):
            for fs, cs, o in zip(ev.fine, ev.coarse, oc.tolist()):
                if fs not in fine_local:
                    fine_local[fs] = len(fine_local)
                    coarse_of.append(cs)
                k3 = (key, fine_local[fs], sp.cond)
                acc[kind].setdefault(k3, [0, 0, 0])[o if kind == "true" else 0] += 1
    out = {"fine": list(fine_local), "coarse": coarse_of}
    for kind, a in acc.items():
        ks = list(a)
        out[kind] = ([k[0] for k in ks], np.array([k[1] for k in ks]), np.array([k[2] for k in ks]),
                     np.array([a[k] for k in ks]))
    return out


def _spec(mzs, ints, ce=20.0):
    return obs.spec_from_row(mzs, ints, chem.ion_mz(M, "[M+H]+"), "[M+H]+", "positive", [ce])


def test_hiding_is_exact():
    ev3, ev7 = evm.events_of_smiles(Q3G), evm.events_of_smiles(Q7G)
    sp1, sp2 = _spec([B_POS, Y0_POS], [0.3, 1.0]), _spec([Y0_POS, 153.018], [1.0, 0.4], 40.0)
    with_x = assemble([_part([("K3", ev3, sp1), ("K7", ev7, sp2)])])
    without = assemble([_part([("K7", ev7, sp2)])])
    f, c = with_x.ids(ev3.fine, ev3.coarse)
    f2, c2 = without.ids(ev3.fine, ev3.coarse)
    for cond in (sp1.cond, sp2.cond):
        a = with_x.lookup(f, c, cond, hidden=("K3",))
        b = without.lookup(f2, c2, cond)
        # types seen only through K3 are unknown to `without`; their probabilities fall back to coarser levels
        for kind in ("true", "decoy"):
            known = f2 >= 0
            assert np.allclose(a[kind][known], b[kind][known])


def test_tables_save_load_roundtrip(tmp_path):
    ev3 = evm.events_of_smiles(Q3G)
    t = assemble([_part([("K3", ev3, _spec([B_POS, Y0_POS], [0.3, 1.0]))])], {"note": "test"})
    t.save(tmp_path)
    u = Tables.load(tmp_path)
    f, c = t.ids(ev3.fine, ev3.coarse)
    cond = obs.cond_index("low", "pos")
    assert np.allclose(t.lookup(f, c, cond)["true"], u.lookup(f, c, cond)["true"], atol=1e-6)
    assert np.allclose(t.lookup(f, c, cond, ("K3",))["true"], u.lookup(f, c, cond, ("K3",))["true"], atol=1e-6)


# ---------------------------------------------------------------- compute
@pytest.fixture(scope="module")
def toy_tables():
    ev3, ev7 = evm.events_of_smiles(Q3G), evm.events_of_smiles(Q7G)
    recs = [("K3", ev3, _spec([B_POS, Y0_POS], [0.3, 1.0])), ("K7", ev7, _spec([Y0_POS, 153.018], [1.0, 0.4], 40.0))]
    return assemble([_part(recs)])


def test_compute_shapes_order_and_missing(toy_tables):
    spectra = pd.DataFrame([row("m1", [B_POS, Y0_POS], [0.3, 1.0]), row("m1", [Y0_POS, B_POS], [1.0, 0.3], ce=(40.0,)),
                            row("m2", [], [])])
    pairs = pd.DataFrame({"molecule_id": ["m1", "m1", "m1", "m2", "m3"], "cand_key": ["K3", "K7", "BAD", "K3", "K3"],
                          "smiles": [Q3G, Q7G, "xx", Q3G, Q3G]})
    fr = compute(spectra, pairs, toy_tables, None, extra=True)
    assert list(fr.columns) == FEATURE_NAMES + EXTRA_NAMES
    assert fr.dtypes.eq(np.float32).all() and len(fr) == len(pairs)
    assert list(fr.index.get_level_values("cand_key")) == list(pairs.cand_key)
    assert np.isfinite(fr.iloc[:2][FEATURE_NAMES].to_numpy()).all()
    assert fr.iloc[2].isna().all() and fr.iloc[3].isna().all() and fr.iloc[4].isna().all()
    assert np.isnan(fr.iloc[0]["ae_x_surv_absz"])             # no survival model given
    assert not np.isinf(fr.to_numpy(dtype=np.float64)).any()


def test_peak_order_and_pair_order_do_not_matter(toy_tables):
    a = pd.DataFrame([row("m1", [B_POS, Y0_POS], [0.3, 1.0])])
    b = pd.DataFrame([row("m1", [Y0_POS, B_POS], [1.0, 0.3])])
    pairs = pd.DataFrame({"molecule_id": ["m1", "m1"], "cand_key": ["K3", "K7"], "smiles": [Q3G, Q7G]})
    fa = compute(a, pairs, toy_tables, None)
    fb = compute(b, pairs.iloc[::-1].reset_index(drop=True), toy_tables, None)
    assert np.allclose(fa.to_numpy(), fb.loc[fa.index].to_numpy(), equal_nan=True)


def test_hidden_truth_changes_only_through_tables(toy_tables):
    spectra = pd.DataFrame([row("m1", [B_POS, Y0_POS], [0.3, 1.0])])
    pairs = pd.DataFrame({"molecule_id": ["m1", "m1"], "cand_key": ["K3", "K7"], "smiles": [Q3G, Q7G]})
    hid = compute(spectra, pairs, toy_tables, None, hidden={"m1": "K3"})
    # the truth K3 is always self-hidden, so its own row does not depend on the hidden map
    plain = compute(spectra, pairs, toy_tables, None)
    assert np.allclose(hid.iloc[0].to_numpy(), plain.iloc[0].to_numpy(), equal_nan=True)


def test_survival_feature(toy_tables):
    sv = {"per_cond": {str(k): [[-2.0, -0.5, 0.0], 1.0, 100] for k in range(obs.N_COND)}}
    prec = chem.ion_mz(M, "[M+H]+")
    spectra = pd.DataFrame([row("m1", [B_POS, Y0_POS, prec], [0.3, 1.0, 0.5])])
    pairs = pd.DataFrame({"molecule_id": ["m1"], "cand_key": ["K3"], "smiles": [Q3G]})
    fr = compute(spectra, pairs, toy_tables, sv, extra=True)
    z = float(fr.iloc[0]["ae_x_surv_z"])
    assert np.isfinite(z) and float(fr.iloc[0]["ae_x_surv_absz"]) == pytest.approx(abs(z), rel=1e-5)


def test_scorer_cache_is_by_smiles(toy_tables):
    sc = Scorer(toy_tables, None)
    ev1, _ = sc.candidate("K3", Q3G)
    ev2, _ = sc.candidate("K3", Q3G)
    ev3, _ = sc.candidate("K3", Q7G)          # same key, other drawing: not served from the cache
    assert ev1 is ev2 and ev3 is not ev1


def test_assemble_with_integer_keys_matches_strings():
    ev3, ev7 = evm.events_of_smiles(Q3G), evm.events_of_smiles(Q7G)
    recs = [("K3", ev3, _spec([B_POS, Y0_POS], [0.3, 1.0])), ("K7", ev7, _spec([Y0_POS, 153.018], [1.0, 0.4], 40.0))]
    a = assemble([_part(recs)])
    vocab = np.array(["K0", "K3", "K5", "K7"], dtype="<U14")
    p = _part(recs)
    for kind in ("true", "decoy"):
        keys, fl, cond, cnt = p[kind]
        p[kind] = (np.searchsorted(vocab, np.asarray(keys)), fl, cond, cnt)
    b = assemble([p], key_vocab=vocab)
    assert list(a.contrib["true"].keys) == list(b.contrib["true"].keys) == ["K3", "K7"]
    f, c = a.ids(ev7.fine, ev7.coarse)
    for cond in range(obs.N_COND):
        for hid in ((), ("K3",), ("K7",)):
            assert np.allclose(a.lookup(f, c, cond, hid)["true"], b.lookup(f, c, cond, hid)["true"])


def test_runs_on_placeholder_test(toy_tables):
    from features.common.paths import raw_dir
    path = raw_dir() / "test.parquet"
    if not path.exists():
        pytest.skip("test.parquet not available")
    spectra = pd.read_parquet(path)
    ids = spectra.molecule_id.drop_duplicates().head(20).tolist()
    spectra = spectra[spectra.molecule_id.isin(ids)]
    pairs = pd.DataFrame([dict(molecule_id=m, cand_key=k, smiles=s) for m in ids
                          for k, s in (("K3", Q3G), ("K7", Q7G), ("CAF", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"))])
    fr = compute(spectra, pairs, toy_tables, None)
    assert len(fr) == len(pairs) and list(fr.columns) == FEATURE_NAMES
    assert not np.isinf(fr.to_numpy(dtype=np.float64)).any()
    assert fr.notna().any().all()


def test_hiding_removes_records_where_structure_was_the_decoy():
    ev3, ev7 = evm.events_of_smiles(Q3G), evm.events_of_smiles(Q7G)
    sp3, sp7 = _spec([B_POS, Y0_POS], [0.3, 1.0]), _spec([Y0_POS, 153.018], [1.0, 0.4], 40.0)
    fine_local, coarse_of = {}, []
    acc = {"true": {}, "decoy": {}}

    def add(kind, owner, ev, sp):
        oc, _ = obs.outcomes(ev, sp)
        for fs, cs, o in zip(ev.fine, ev.coarse, oc.tolist()):
            if fs not in fine_local:
                fine_local[fs] = len(fine_local)
                coarse_of.append(cs)
            acc[kind].setdefault((owner, fine_local[fs], sp.cond), [0, 0, 0])[o] += 1

    add("true", "K3", ev3, sp3)
    add("true", "K7", ev7, sp7)
    add("decoy", "K3", ev7, sp3)          # K3's spectrum scored with its decoy K7
    add("decoy", "K7", ev3, sp7)          # K7's spectrum scored with its decoy K3
    part = {"fine": list(fine_local), "coarse": coarse_of}
    for kind, a in acc.items():
        ks = list(a)
        part[kind] = ([k[0] for k in ks], np.array([k[1] for k in ks]), np.array([k[2] for k in ks]),
                      np.array([a[k] for k in ks]))
    t = assemble([part])
    t.contrib["decoy"].dkeys = np.array(["K7", "K3"], dtype="<U14")      # owners are sorted: K3, K7
    assert t.hidden_owners(["K3"]) == {"true": ["K3"], "decoy": ["K3", "K7"]}
    f, c = t.ids(ev3.fine, ev3.coarse)
    for cond in (sp3.cond, sp7.cond):
        p = t.lookup(f, c, cond, hidden=("K3",))["decoy"]
        assert np.allclose(p, 1.0 / 3.0)       # every decoy record is gone: only the uniform prior is left
        q = t.lookup(f, c, cond)["decoy"]
        assert not np.allclose(q, 1.0 / 3.0)

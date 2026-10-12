"""F3-cs: descriptors of a candidate structure (no spectrum).

    from features.f3_cs.compute import compute, FEATURE_NAMES
    table = compute(cands)                    # cands: cand_key, smiles
    table = compute(cands, priors=tables)     # tables: features.f3_cs.priors.PriorTables

Returns float32 indexed by cand_key with exactly FEATURE_NAMES. Everything is
computed on the stereo-stripped molecule. An unparseable SMILES gives a row of
NaN. Without `priors` the cs_prior_* columns are NaN.

Definitions live in specs.py (rows) and smarts.py (substructure patterns).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from features.common import chem, vocab
from features.common.spec import NOT_RANKER
from features.f3_cs.smarts import SUBSTRUCTURE_DEFS
from features.f3_cs.specs import SPECS

RDLogger.DisableLog("rdApp.*")

ALL_NAMES = [s.name for s in SPECS]                                       # every implemented column
FEATURE_NAMES = [s.name for s in SPECS if s.status != "dropped"]          # every returned column, in order
RANKER_FEATURES = [s.name for s in SPECS if s.status not in NOT_RANKER]   # proposed ranker inputs
INTERFACE_NAMES = [f"cs_n_{sid}" for sid in vocab.SUBSTRUCTURES]          # what F4 reads, ranker feature or not
PRIOR_NAMES = [s.name for s in SPECS if s.prior]

_SP3 = Chem.HybridizationType.SP3
_SINGLE = Chem.BondType.SINGLE
_DOUBLE = Chem.BondType.DOUBLE
_H = chem.MONO["H"]
_PT = Chem.GetPeriodicTable()


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------
def parse(smiles):
    """Stereo-stripped RDKit molecule, or None."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        Chem.RemoveStereochemistry(mol)
        return mol
    except Exception:
        return None


# --------------------------------------------------------------------------
# substructure counts
# --------------------------------------------------------------------------
_COMPILED: dict | None = None


def _compiled():
    global _COMPILED
    if _COMPILED is None:
        out = {}
        for sid, d in SUBSTRUCTURE_DEFS.items():
            patts = []
            for sma in d["smarts"]:
                q = Chem.MolFromSmarts(sma)
                if q is None:
                    raise ValueError(f"bad SMARTS for {sid}: {sma}")
                anchors = sorted((a.GetAtomMapNum(), a.GetIdx()) for a in q.GetAtoms() if a.GetAtomMapNum())
                if not anchors:
                    raise ValueError(f"no anchor atom in SMARTS for {sid}: {sma}")
                patts.append((q, tuple(i for _, i in anchors)))
            out[sid] = patts
        _COMPILED = out
    return _COMPILED


def _count(mol, patts) -> int:
    """Distinct anchor-atom sets over all patterns."""
    keys = set()
    for q, anchors in patts:
        for match in mol.GetSubstructMatches(q, uniquify=False, maxMatches=20000):
            keys.add(tuple(sorted(match[i] for i in anchors)))
    return len(keys)


def count_sugar_rings(mol) -> int:
    """`sugar_any`: see smarts.SUBSTRUCTURE_DEFS['sugar_any'] for the definition."""
    n = 0
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) not in (5, 6):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        oxy = [a for a in atoms if a.GetAtomicNum() == 8]
        carbons = [a for a in atoms if a.GetAtomicNum() == 6]
        if len(oxy) != 1 or len(carbons) != len(ring) - 1:
            continue
        if any(a.GetIsAromatic() or a.GetHybridization() != _SP3 for a in carbons):
            continue
        ringset, o_idx = set(ring), oxy[0].GetIdx()
        n_oxy, anomeric = 0, False
        for a in carbons:
            exo = [nb for nb in a.GetNeighbors() if nb.GetIdx() not in ringset]
            hetero = any(nb.GetAtomicNum() in (7, 8) for nb in exo)
            n_oxy += hetero
            if mol.GetBondBetweenAtoms(a.GetIdx(), o_idx) is not None:
                if hetero or any(nb.GetAtomicNum() == 6 and nb.GetIsAromatic() for nb in exo):
                    anomeric = True
        if anomeric and n_oxy >= (3 if len(ring) == 6 else 2):
            n += 1
    return n


def substructure_counts(mol) -> dict:
    out = {}
    for sid, patts in _compiled().items():
        out[f"cs_n_{sid}"] = count_sugar_rings(mol) if sid == "sugar_any" else _count(mol, patts)
    return out


# --------------------------------------------------------------------------
# formula level
# --------------------------------------------------------------------------
def composition(mol) -> dict:
    comp: dict[str, int] = {}
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        comp[sym] = comp.get(sym, 0) + 1
        h = a.GetTotalNumHs()
        if h:
            comp["H"] = comp.get("H", 0) + h
    return comp


def formula_key(comp: dict) -> str:
    """Order-independent formula string (elements sorted), used to compare formulas."""
    return "".join(f"{el}{comp[el]}" for el in sorted(comp))


_ODD_VALENCE = {"H", "F", "Cl", "Br", "I", "Li", "Na", "K", "N", "P", "B", "As"}
_MIN_VALENCE = {"H": 1, "F": 1, "Cl": 1, "Br": 1, "I": 1, "Li": 1, "Na": 1, "K": 1, "O": 2, "S": 2,
                "Se": 2, "Mg": 2, "Ca": 2, "N": 3, "P": 3, "B": 3, "As": 3, "C": 4, "Si": 4}


def golden_violations(comp: dict, charge: int = 0) -> int:
    """Number of failed Seven-Golden-Rules formula checks (0-4); see the spec row."""
    g = lambda el: comp.get(el, 0)
    c, n, o, p, s = g("C"), g("N"), g("O"), g("P"), g("S")
    viol = 0
    n_atoms = sum(comp.values())
    odd = sum(v for el, v in comp.items() if el in _ODD_VALENCE)
    val = sum(_MIN_VALENCE.get(el, 2) * v for el, v in comp.items())
    if (odd + abs(charge)) % 2 or val < 2 * (n_atoms - 1):
        viol += 1
    if c:
        if not 0.2 <= g("H") / c <= 3.1:
            viol += 1
        if (n / c > 1.3 or o / c > 1.2 or p / c > 0.3 or s / c > 0.8 or g("F") / c > 1.5
                or g("Cl") / c > 0.8 or g("Br") / c > 0.8):
            viol += 1
    else:
        viol += 2
    bad = False
    if min(n, o, p, s) > 1 and not (n < 10 and o < 20 and p < 4 and s < 3):
        bad = True
    if min(n, o, p) > 3 and not (n < 11 and o < 22 and p < 6):
        bad = True
    if min(o, p, s) > 1 and not (o < 14 and p < 3 and s < 3):
        bad = True
    if min(p, s, n) > 1 and not (p < 3 and s < 3 and n < 4):
        bad = True
    if min(n, o, s) > 6 and not (n < 19 and o < 14 and s < 8):
        bad = True
    return viol + bad


def formula_features(mol) -> dict:
    comp = composition(mol)
    c = comp.get("C", 0)
    known = all(el in chem.MONO for el in comp)
    out = dict(cs_f_n_c=c, cs_f_n_h=comp.get("H", 0), cs_f_n_n=comp.get("N", 0),
               cs_f_n_o=comp.get("O", 0), cs_f_n_s=comp.get("S", 0),
               cs_f_rdbe=chem.rdbe(comp),
               cs_f_h_per_c=comp.get("H", 0) / c if c else np.nan,
               cs_f_o_per_c=comp.get("O", 0) / c if c else np.nan,
               cs_f_golden_viol=golden_violations(comp, Chem.GetFormalCharge(mol)))
    if known:
        mono = chem.composition_mass(comp)
        nominal = sum(round(chem.MONO[el]) * v for el, v in comp.items())
        m1, m2 = chem.isotope_ratios(comp)
        out.update(cs_f_rel_mass_defect=1e6 * (mono - nominal) / mono, cs_f_iso_m1=m1, cs_f_iso_m2=m2)
    else:
        out.update(cs_f_rel_mass_defect=np.nan, cs_f_iso_m1=np.nan, cs_f_iso_m2=np.nan)
    return out


# --------------------------------------------------------------------------
# skeleton
# --------------------------------------------------------------------------
def ring_systems(mol) -> list[set]:
    """Atom sets of ring systems: components of the graph of ring bonds."""
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for b in mol.GetBonds():
        if b.IsInRing():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            parent.setdefault(i, i)
            parent.setdefault(j, j)
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
    groups: dict[int, set] = {}
    for x in parent:
        groups.setdefault(find(x), set()).add(x)
    return list(groups.values())


def skeleton_features(mol) -> dict:
    ri = mol.GetRingInfo()
    heavy = mol.GetNumHeavyAtoms()
    systems = ring_systems(mol)
    sizes = [len(r) for r in ri.AtomRings()]
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol).GetNumHeavyAtoms()
    except Exception:
        scaffold = np.nan
    try:
        n_stereo = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False))
    except Exception:
        n_stereo = np.nan
    n_c = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
    return dict(
        cs_sk_n_rings=ri.NumRings(),
        cs_sk_n_arom_rings=rdMolDescriptors.CalcNumAromaticRings(mol),
        cs_sk_n_ring_systems=len(systems),
        cs_sk_largest_ring_system=max((len(s) for s in systems), default=0),
        cs_sk_n_spiro=rdMolDescriptors.CalcNumSpiroAtoms(mol),
        cs_sk_n_bridgehead=rdMolDescriptors.CalcNumBridgeheadAtoms(mol),
        cs_sk_fsp3=rdMolDescriptors.CalcFractionCSP3(mol) if n_c else np.nan,
        cs_sk_n_rot=rdMolDescriptors.CalcNumRotatableBonds(mol),
        cs_sk_n_stereo=n_stereo,
        cs_sk_scaffold_frac=scaffold / heavy if heavy else np.nan,
        cs_sk_max_ring_size=max(sizes, default=0),
        cs_sk_n_cc_double=sum(1 for b in mol.GetBonds() if b.GetBondType() == _DOUBLE and not b.GetIsAromatic()
                              and b.GetBeginAtom().GetAtomicNum() == 6 and b.GetEndAtom().GetAtomicNum() == 6),
    )


# --------------------------------------------------------------------------
# ionisation sites
# --------------------------------------------------------------------------
_ION_SMARTS = {
    # strongly basic amine N: sp3, C/H neighbours only, not conjugated with C=X, an arene or an alkene
    "basic_amine": "[NX3;!$(N[#6]=[O,S,N]);!$(N[S,P,#7,#8]);!$(Na);!$(N[CX3]=[CX3]);!$(N[CX2]);$(N[#6])]",
    "amine_cation": "[NX4+;!H0;$(N[#6])]",
    "amidine": "[CX3;!$(C=[O,S])](=[#7])[#7]",
    "pyridine_n": "[nX2]",
    "imine": "[NX2]=[#6]",
    "any_n": "[#7]",
    "amide_like": "[#6,#16,#15]=[OX1]",
    "sulfoxide": "[SX3]=[OX1]",
    "any_o_s": "[#8,#16]",
    "strong_acid": "[SX4,PX4](=[OX1])[OX2H1,OX1-]",
    "carboxylic": "[CX3](=[OX1])[OX2H1,OX1-]",
    "tetrazole": "c1nnn[nH]1",
    "acid2": "[$([OX2H1,OX1-]c),$([OX2H1][CX3]=[CX3]),$([SX2H1]),$([NX3H1]([#6]=O)[#6]=O),$([nX3H1]),"
             "$([NX3;H1,H2]S(=O)=O)]",
    "acid1": "[$([OX2H1]),$([#7;!H0])]",
}
_ION_Q: dict | None = None
_LAB_Q: dict | None = None
_LAB_SMARTS = {
    "glycosidic": "[CX4;R:1](@[OX2;R])!@[OX2;H0:2][#6]",
    "activated": "[CX4;$([CX4]a),$([CX4][CX3]=[CX3]):1]!@;-[!#1;!a;!$([CX3]=[CX3]):2]",
    "hetero_cut": "[#6;!D1:1]!@;-[#7,#8,#16;!D1:2]",
}


def _queries(store_name: str, table: dict) -> dict:
    cache = globals()[store_name]
    if cache is None:
        cache = {k: Chem.MolFromSmarts(v) for k, v in table.items()}
        bad = [k for k, v in cache.items() if v is None]
        if bad:
            raise ValueError(f"bad SMARTS: {bad}")
        globals()[store_name] = cache
    return cache


def _n(mol, q) -> int:
    return len(mol.GetSubstructMatches(q, maxMatches=20000))


def ionisation_features(mol) -> dict:
    q = _queries("_ION_Q", _ION_SMARTS)
    has = lambda k: mol.HasSubstructMatch(q[k])
    n_amidine = _n(mol, q["amidine"])
    n_basic = _n(mol, q["basic_amine"]) + _n(mol, q["amine_cation"]) + n_amidine
    if n_amidine:
        pa = 6
    elif n_basic:
        pa = 5
    elif has("pyridine_n") or has("imine"):
        pa = 4
    elif has("any_n") or has("sulfoxide"):
        pa = 3
    elif has("amide_like"):
        pa = 2
    elif has("any_o_s"):
        pa = 1
    else:
        pa = 0
    if has("strong_acid"):
        acid = 4
    elif has("carboxylic") or has("tetrazole"):
        acid = 3
    elif has("acid2"):
        acid = 2
    elif has("acid1"):
        acid = 1
    else:
        acid = 0
    perm = 0
    for a in mol.GetAtoms():
        if a.GetFormalCharge() == 1 and a.GetAtomicNum() in (7, 8, 15, 16) and a.GetTotalNumHs() == 0:
            if not any(nb.GetFormalCharge() < 0 for nb in a.GetNeighbors()):
                perm += 1
    pairs = set()
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if a1.GetAtomicNum() != 6 or a2.GetAtomicNum() != 6:
            continue
        o1 = [nb.GetIdx() for nb in a1.GetNeighbors() if nb.GetAtomicNum() == 8]
        o2 = [nb.GetIdx() for nb in a2.GetNeighbors() if nb.GetAtomicNum() == 8]
        for i in o1:
            for j in o2:
                if i != j:
                    pairs.add((min(i, j), max(i, j)))
    hbd = sum(a.GetTotalNumHs() for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8, 16))
    return dict(cs_ion_n_basic_n=n_basic, cs_ion_pa_class=pa, cs_ion_acid_class=acid,
                cs_ion_n_perm_pos=perm, cs_ion_zwitterion=float((n_basic > 0 or perm > 0) and acid >= 3),
                cs_ion_n_chelate=len(pairs), cs_ion_n_hbd=hbd)


# --------------------------------------------------------------------------
# lability
# --------------------------------------------------------------------------
def _atom_mass(a) -> float:
    sym = a.GetSymbol()
    base = chem.MONO[sym] if sym in chem.MONO else _PT.GetMostCommonIsotopeMass(a.GetAtomicNum())
    return base + a.GetTotalNumHs() * _H


def _pair_count(mol, q) -> int:
    anchors = sorted((a.GetAtomMapNum(), a.GetIdx()) for a in q.GetAtoms() if a.GetAtomMapNum())
    idx = [i for _, i in anchors]
    return len({tuple(sorted(m[i] for i in idx)) for m in mol.GetSubstructMatches(q, uniquify=False, maxMatches=20000)})


def lability_features(mol) -> dict:
    q = _queries("_LAB_Q", _LAB_SMARTS)
    n = mol.GetNumAtoms()
    masses = [_atom_mass(a) for a in mol.GetAtoms()]
    total = sum(masses)
    adj = [[] for _ in range(n)]
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i].append(j)
        adj[j].append(i)
    # largest rigid block: delete acyclic single bonds between two non-terminal heavy atoms
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    best = 0.0
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        acyclic_single = (not b.IsInRing()) and b.GetBondType() == _SINGLE
        if acyclic_single and len(adj[i]) > 1 and len(adj[j]) > 1:
            pass
        else:
            parent[find(i)] = find(j)
        if acyclic_single:                      # a bridge: mass of the side holding i
            seen, stack, side = {i}, [i], 0.0
            while stack:
                x = stack.pop()
                side += masses[x]
                for y in adj[x]:
                    if y not in seen and not (x == i and y == j):
                        seen.add(y)
                        stack.append(y)
            best = max(best, min(side, total - side) / total)
    sizes: dict[int, int] = {}
    for x in range(n):
        r = find(x)
        sizes[r] = sizes.get(r, 0) + 1
    return dict(cs_lab_n_glycosidic=_pair_count(mol, q["glycosidic"]),
                cs_lab_n_activated=_pair_count(mol, q["activated"]),
                cs_lab_n_hetero_cut=_pair_count(mol, q["hetero_cut"]),
                cs_lab_rigid_frac=max(sizes.values()) / n if n else np.nan,
                cs_lab_cut_balance=best)


# --------------------------------------------------------------------------
# whole-molecule scores
# --------------------------------------------------------------------------
_NP_MODEL = None
_SCORERS = None


def _scorers():
    global _SCORERS, _NP_MODEL
    if _SCORERS is None:
        import contextlib
        import io
        from rdkit.Contrib.NP_Score import npscorer
        from rdkit.Contrib.SA_Score import sascorer
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            _NP_MODEL = npscorer.readNPModel()
        _SCORERS = (npscorer, sascorer)
    return _SCORERS


def score_features(mol) -> dict:
    npscorer, sascorer = _scorers()
    out = {}
    for name, fn in (("cs_sc_np_like", lambda: npscorer.scoreMol(mol, _NP_MODEL)),
                     ("cs_sc_sa", lambda: sascorer.calculateScore(mol)),
                     ("cs_sc_tpsa", lambda: rdMolDescriptors.CalcTPSA(mol)),
                     ("cs_sc_logp", lambda: Crippen.MolLogP(mol))):
        try:
            v = float(fn())
            out[name] = v if math.isfinite(v) else np.nan
        except Exception:
            out[name] = np.nan
    return out


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------
def describe(mol) -> dict:
    """Every non-prior column for one stereo-stripped molecule."""
    out = substructure_counts(mol)
    out.update(formula_features(mol))
    out.update(skeleton_features(mol))
    out.update(ionisation_features(mol))
    out.update(lability_features(mol))
    out.update(score_features(mol))
    return out


def compute(cands: pd.DataFrame, priors=None, names=None) -> pd.DataFrame:
    """One row per row of `cands` (cand_key, smiles), indexed by cand_key."""
    names = list(FEATURE_NAMES if names is None else names)
    assert set(vocab.SUBSTRUCTURES) == set(SUBSTRUCTURE_DEFS), "vocab.SUBSTRUCTURES and smarts.py disagree"
    want_prior = priors is not None and any(n in PRIOR_NAMES for n in names)
    rows, cache = [], {}
    for smi in cands["smiles"].tolist():
        if smi in cache:
            rows.append(cache[smi])
            continue
        mol = parse(smi)
        row = {}
        if mol is not None:
            try:
                row = describe(mol)
                if want_prior:
                    row.update(priors.features(mol))
            except Exception:
                row = {}
        cache[smi] = row
        rows.append(row)
    table = pd.DataFrame(rows, columns=ALL_NAMES, index=pd.Index(cands["cand_key"].to_numpy(), name="cand_key"))
    return table[names].astype("float32")

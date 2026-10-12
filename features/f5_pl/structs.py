"""RDKit descriptors of a structure used by F5: Morgan bits, MACCS keys, element counts.

F5 does not read F3's substructure vocabulary (LEDGER.md, interface columns), so
library structures and candidates are described here with RDKit's own keys.
"""
from __future__ import annotations

import numpy as np

MORGAN_BITS = 2048          # radius 2, for Tanimoto / containment to analogs
MORGAN_TE_BITS = 1024       # radius 1, folded, vocabulary of the Morgan count table
MACCS_BITS = 167            # RDKit MACCS keys; bit 0 is unused
ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B", "Se", "Na", "K", "other")
_EL_INDEX = {e: i for i, e in enumerate(ELEMENTS)}


def describe(smiles):
    """(ok, morgan2 packed uint8[256], morgan1 packed uint8[128], maccs packed uint8[21], elements int16[16],
    scaffold int64). scaffold is a hash of the generic Murcko scaffold SMILES; 0 for acyclic or unparsed."""
    import hashlib
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    empty = (False, np.zeros(MORGAN_BITS // 8, np.uint8), np.zeros(MORGAN_TE_BITS // 8, np.uint8),
             np.zeros((MACCS_BITS + 7) // 8, np.uint8), np.zeros(len(ELEMENTS), np.int16), 0)
    if not isinstance(smiles, str) or not smiles:
        return empty
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return empty
        g2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=MORGAN_BITS)
        g1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=MORGAN_TE_BITS)
        m2 = np.packbits(g2.GetFingerprintAsNumPy(mol).astype(bool))
        m1 = np.packbits(g1.GetFingerprintAsNumPy(mol).astype(bool))
        maccs = np.zeros(MACCS_BITS, bool)
        maccs[list(MACCSkeys.GenMACCSKeys(mol).GetOnBits())] = True
        el = np.zeros(len(ELEMENTS), np.int16)
        for atom in mol.GetAtoms():
            el[_EL_INDEX.get(atom.GetSymbol(), len(ELEMENTS) - 1)] += 1
            el[1] += atom.GetTotalNumHs()
        scaffold = 0
        try:
            core = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol)))
            if core:
                scaffold = int.from_bytes(hashlib.blake2b(core.encode(), digest_size=8).digest(), "little", signed=True)
        except Exception:
            scaffold = 0
        return True, m2, m1, np.packbits(maccs), el, scaffold
    except Exception:
        return empty


def describe_many(smiles_list, n_proc: int = 0):
    """Stacked arrays for a list of SMILES: ok[n], morgan2[n,256], morgan1[n,128], maccs[n,21], elements[n,16],
    scaffold[n]."""
    smiles_list = list(smiles_list)
    if n_proc and len(smiles_list) > 2000:
        from multiprocessing import Pool
        with Pool(n_proc) as pool:
            rows = pool.map(describe, smiles_list, chunksize=256)
    else:
        rows = [describe(s) for s in smiles_list]
    n = len(rows)
    ok = np.array([r[0] for r in rows], dtype=bool).reshape(n)
    stack = lambda k, width: (np.stack([r[k] for r in rows]) if n else np.zeros((0, width), rows[0][k].dtype if n else np.uint8))
    return (ok, stack(1, MORGAN_BITS // 8), stack(2, MORGAN_TE_BITS // 8), stack(3, (MACCS_BITS + 7) // 8),
            (np.stack([r[4] for r in rows]) if n else np.zeros((0, len(ELEMENTS)), np.int16)),
            np.array([r[5] for r in rows], dtype=np.int64).reshape(n))


def unpack(bits: np.ndarray, width: int) -> np.ndarray:
    """Packed uint8 rows -> float32 0/1 matrix of `width` columns."""
    if bits.shape[0] == 0:
        return np.zeros((0, width), np.float32)
    return np.unpackbits(bits, axis=1)[:, :width].astype(np.float32)


def formula_id(el: np.ndarray) -> np.ndarray:
    """One int64 per element-count row; equal ids mean equal molecular formula."""
    primes = np.array([1000003, 999983, 998244353, 19260817, 1000033, 10007, 10009, 10037, 10039, 10061,
                       10067, 10069, 10079, 10091, 10093, 10099], dtype=np.int64)
    return (np.asarray(el, dtype=np.int64) * primes).sum(axis=-1)


# Formula differences (candidate minus analog) that correspond to one common biosynthetic
# or derivatisation step. Element order: C, H, N, O, S, P. Signs: both directions count.
KNOWN_MODS = {
    "methyl": (1, 2, 0, 0, 0, 0), "hydroxyl": (0, 0, 0, 1, 0, 0), "h2": (0, 2, 0, 0, 0, 0),
    "water": (0, 2, 0, 1, 0, 0), "methoxy": (1, 2, 0, 1, 0, 0), "acetyl": (2, 2, 0, 1, 0, 0),
    "carbonyl": (1, 0, 0, 1, 0, 0), "carboxyl": (1, 0, 0, 2, 0, 0), "ethyl": (2, 4, 0, 0, 0, 0),
    "prenyl": (5, 8, 0, 0, 0, 0), "hexose": (6, 10, 0, 5, 0, 0), "deoxyhexose": (6, 10, 0, 4, 0, 0),
    "pentose": (5, 8, 0, 4, 0, 0), "hexuronic": (6, 8, 0, 6, 0, 0), "sulfate": (0, 0, 0, 3, 1, 0),
    "phosphate": (0, 1, 0, 3, 0, 1), "amine": (0, 1, 1, 0, 0, 0), "oxo_h2": (0, -2, 0, 1, 0, 0),
    "malonyl": (3, 2, 0, 3, 0, 0), "nh_o_swap": (0, 1, 1, -1, 0, 0), "ch2_o_swap": (1, 2, 0, -1, 0, 0),
    "c2h2": (2, 2, 0, 0, 0, 0), "caffeoyl": (9, 6, 0, 3, 0, 0), "coumaroyl": (9, 6, 0, 2, 0, 0),
    "feruloyl": (10, 8, 0, 3, 0, 0), "galloyl": (7, 4, 0, 4, 0, 0),
}
_KNOWN = np.array(list(KNOWN_MODS.values()), dtype=np.int16)


def is_known_mod(diff: np.ndarray) -> np.ndarray:
    """diff: [..., 16] element-count differences. True where the difference is +- one KNOWN_MODS entry."""
    diff = np.asarray(diff, dtype=np.int16)
    six, rest = diff[..., :6], diff[..., 6:]
    clean = (rest == 0).all(axis=-1)
    hit = ((six[..., None, :] == _KNOWN).all(axis=-1) | (six[..., None, :] == -_KNOWN).all(axis=-1)).any(axis=-1)
    return hit & clean

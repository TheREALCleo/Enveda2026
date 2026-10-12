"""Where the competition files and the local feature-engineering sample live."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = REPO_ROOT / "data" / "fe_sample"   # ignored by git; never commit
KAGGLE_DIR = Path("/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra")


def raw_dir() -> Path:
    """Directory holding train.parquet / test.parquet.

    Order: $ENVEDA_RAW_DIR, then data/raw under this checkout or any parent
    (a git worktree sits inside the main checkout), then the Kaggle mount.
    """
    env = os.environ.get("ENVEDA_RAW_DIR")
    if env:
        return Path(env)
    for base in (REPO_ROOT, *REPO_ROOT.parents):
        cand = base / "data" / "raw"
        if (cand / "train.parquet").exists():
            return cand
    return KAGGLE_DIR


def metric_key(smiles: str):
    """Official scoring key (competition.md); None when the SMILES does not parse.

    Needs RDKit 2026.03.3: tautomer output changes between releases.
    """
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.RemoveStereochemistry(mol)
        canonical = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
        return Chem.MolToInchiKey(canonical)[:14]
    except Exception:
        return None

"""FeatureSpec: one ledger row. Each family's specs.py holds a list of these.

specs.py files must stay import-safe without RDKit, because the ledger tool
imports every family on machines where RDKit cannot load.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

LEVELS = ("molecule", "candidate", "pair")
# 'interface': computed and read by another family, but not proposed as a ranker
# feature (a rare detector or substructure count that only matters through F4's
# agreement scores). Interface rows stay in the ledger and outside the 400-500 count.
STATUSES = ("planned", "implemented", "verified_local", "needs_rdkit_run", "interface", "dropped")
NOT_RANKER = ("interface", "dropped")
LEAKAGE = ("none", "oof")
COSTS = ("low", "med", "high")

# family key -> (name prefix, level, owner brief)
FAMILIES = {
    "f1_qa": ("qa_", "molecule", "acquisition, precursor, spectrum shape, energy series"),
    "f2_qc": ("qc_", "molecule", "fragment chemistry evidence detectors"),
    "f3_cs": ("cs_", "candidate", "candidate formula and structure descriptors"),
    "f3_cf": ("cf_", "pair", "in-silico fragmentation of the candidate against the query"),
    "f4_pm": ("pm_", "pair", "label-free query x candidate consistency"),
    "f5_pl": ("pl_", "pair", "evidence transferred from labelled training rows"),
}


@dataclass(frozen=True)
class FeatureSpec:
    name: str          # '<prefix><group>_<what>', lower snake case
    family: str        # key of FAMILIES
    group: str         # sub-family, e.g. 'isotope', 'neutral_loss'
    definition: str    # exact and reproducible: units, tolerance, peak preset, pooling
    example: str       # one worked example with numbers
    rationale: str     # mechanism: why it separates truth from decoys, or what it predicts
    source: str        # paper / repository URL, or 'own'
    inputs: tuple      # test columns and candidate fields read
    missing: str       # value emitted when undefined, and what that means
    norm: str          # range or normalisation
    preset: str = ""   # clean_peaks preset, when spectra are read
    needs_rdkit: bool = False
    needs_library: bool = False   # reads labelled training spectra or structures
    leakage: str = "none"         # 'oof': must be built leave-structure-out / out-of-fold
    cost: str = "low"
    prior: bool = False           # popularity or frequency prior; ablate separately
    status: str = "planned"
    notes: str = ""

    def problems(self) -> list[str]:
        out = []
        if self.family not in FAMILIES:
            return [f"{self.name}: unknown family {self.family!r}"]
        prefix, level, _ = FAMILIES[self.family]
        if not self.name.startswith(prefix):
            out.append(f"{self.name}: name must start with {prefix!r}")
        if self.name != self.name.lower() or " " in self.name:
            out.append(f"{self.name}: name must be lower snake case")
        if self.status not in STATUSES:
            out.append(f"{self.name}: bad status {self.status!r}")
        if self.leakage not in LEAKAGE:
            out.append(f"{self.name}: bad leakage {self.leakage!r}")
        if self.cost not in COSTS:
            out.append(f"{self.name}: bad cost {self.cost!r}")
        if self.needs_library and self.leakage != "oof":
            out.append(f"{self.name}: needs_library features must declare leakage='oof'")
        for field in ("group", "definition", "example", "rationale", "source", "missing", "norm"):
            if not str(getattr(self, field)).strip():
                out.append(f"{self.name}: empty {field}")
        if not self.inputs:
            out.append(f"{self.name}: empty inputs")
        return out

    def row(self) -> dict:
        d = asdict(self)
        d["level"] = FAMILIES[self.family][1]
        d["inputs"] = "|".join(self.inputs)
        return d

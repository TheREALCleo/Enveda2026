"""Shared mass arithmetic: element masses, formula parsing, adduct algebra.

Owned by the orchestrator. Feature families import from here and never
redefine masses, adducts or tolerances locally, so every family agrees on
what a neutral mass or a ppm error is.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

ELECTRON = 0.00054857990907
PROTON = 1.00727646688

# Monoisotopic masses (most abundant isotope), u.
MONO = {
    "H": 1.00782503223, "B": 11.00930536, "C": 12.0, "N": 14.00307400443,
    "O": 15.99491461957, "F": 18.99840316273, "Na": 22.9897692820,
    "Mg": 23.985041697, "Si": 27.97692653465, "P": 30.97376199842,
    "S": 31.9720711744, "Cl": 34.968852682, "K": 38.9637064864,
    "Ca": 39.962590863, "Fe": 55.93493633, "Co": 58.93319429,
    "Cu": 62.92959772, "Zn": 63.92914201, "As": 74.92159457,
    "Se": 79.9165218, "Br": 78.9183376, "I": 126.9044719,
    "Li": 7.0160034366, "Pt": 194.9647917, "Sn": 119.90220163,
}

# Mass and relative abundance of the first heavy isotopes, for isotope-pattern work.
# (delta mass to the monoisotopic peak, natural abundance ratio heavy/light)
ISOTOPE_M1 = {"C": (1.0033548378, 0.010816), "H": (1.00627674589, 0.000115),
              "N": (0.99703489444, 0.003653), "O": (1.00421708, 0.000381),
              "S": (0.99938776, 0.007895), "Si": (0.99956819, 0.050778)}
ISOTOPE_M2 = {"O": (2.00424638, 0.002055), "S": (1.9957959, 0.044741),
              "Cl": (1.99704991, 0.319957), "Br": (1.9979535, 0.972775),
              "Si": (1.99684369, 0.033473), "K": (1.99811877, 0.072168)}

# The ten adducts the hosts list for the hidden test (data.md).
TEST_ADDUCTS = (
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
)

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")
_ADDUCT = re.compile(r"^\[(\d*)M([^\]]*)\](\d*)([+-])$")
_ADDUCT_TERM = re.compile(r"([+-])(\d*)([A-Za-z0-9]+)")


@lru_cache(maxsize=200_000)
def parse_formula(formula: str) -> dict[str, int]:
    """'C6H12O6' -> {'C': 6, 'H': 12, 'O': 6}. Charges and dots are not supported."""
    out: dict[str, int] = {}
    pos = 0
    for m in _FORMULA_TOKEN.finditer(formula):
        if m.start() != pos:
            raise ValueError(f"unparseable formula: {formula!r}")
        pos = m.end()
        el, n = m.group(1), int(m.group(2) or 1)
        if el not in MONO:
            raise ValueError(f"unknown element {el!r} in {formula!r}")
        out[el] = out.get(el, 0) + n
    if pos != len(formula) or not out:
        raise ValueError(f"unparseable formula: {formula!r}")
    return out


def composition_mass(comp: dict[str, int]) -> float:
    return sum(MONO[el] * n for el, n in comp.items())


def formula_mass(formula: str) -> float:
    """Neutral monoisotopic mass of a formula string."""
    return composition_mass(parse_formula(formula))


def rdbe(comp: dict[str, int]) -> float:
    """Rings plus double bonds for a composition (halogens and alkali metals count as H)."""
    c = comp.get("C", 0) + comp.get("Si", 0)
    h = sum(comp.get(x, 0) for x in ("H", "F", "Cl", "Br", "I", "Na", "K", "Li"))
    n = comp.get("N", 0) + comp.get("P", 0) + comp.get("B", 0)
    return c - h / 2.0 + n / 2.0 + 1.0


def isotope_ratios(comp: dict[str, int]) -> tuple[float, float]:
    """Expected (M+1)/M and (M+2)/M intensity ratios for a composition.

    Binomial expansion to second order at unit resolution: the M+2 peak sums
    the single heavy isotopes (34S, 37Cl, 81Br, 18O) and pairs of M+1 isotopes.

    Do not compare the second value with qc_iso_m2_ratio. That feature reads
    only M + 1.9958 to M + 1.9980 (34S, 37Cl, 81Br); the 13C2 and 18O peaks sit
    above the organizers' +2.0 Da cut. Its counterpart is
    0.320 nCl + 0.973 nBr + 0.045 nS (features/f2_qc/REPORT.md, isotope section).
    """
    m1 = sum(n * ISOTOPE_M1[el][1] for el, n in comp.items() if el in ISOTOPE_M1 and n > 0)
    squares = sum(n * ISOTOPE_M1[el][1] ** 2 for el, n in comp.items() if el in ISOTOPE_M1 and n > 0)
    m2 = sum(n * ISOTOPE_M2[el][1] for el, n in comp.items() if el in ISOTOPE_M2 and n > 0)
    return m1, m2 + (m1 * m1 - squares) / 2.0


@dataclass(frozen=True)
class Adduct:
    name: str
    n_mol: int                 # M multiplier (2 for dimers)
    delta: tuple               # sorted ((element, signed count), ...) added to n_mol*M
    charge: int                # signed

    @property
    def delta_mass(self) -> float:
        return sum(MONO[el] * n for el, n in self.delta)

    def ion_mz(self, neutral_mass: float) -> float:
        return (self.n_mol * neutral_mass + self.delta_mass - self.charge * ELECTRON) / abs(self.charge)

    def neutral_mass(self, mz: float) -> float:
        return (mz * abs(self.charge) - self.delta_mass + self.charge * ELECTRON) / self.n_mol

    def ion_composition(self, comp: dict[str, int]) -> dict[str, int]:
        """Elemental composition of the precursor ion for a neutral composition."""
        out = {el: n * self.n_mol for el, n in comp.items()}
        for el, n in self.delta:
            out[el] = out.get(el, 0) + n
        return out


@lru_cache(maxsize=4096)
def parse_adduct(name: str) -> Adduct:
    """Parse '[2M+CH2O2-H]-', '[M+2Na-H]+', '[M]+', '[M+2H]2+' and similar."""
    m = _ADDUCT.match(name.strip())
    if not m:
        raise ValueError(f"unparseable adduct: {name!r}")
    n_mol = int(m.group(1) or 1)
    charge = int(m.group(3) or 1) * (1 if m.group(4) == "+" else -1)
    body, delta, pos = m.group(2), {}, 0
    for t in _ADDUCT_TERM.finditer(body):
        if t.start() != pos:
            raise ValueError(f"unparseable adduct: {name!r}")
        pos = t.end()
        sign = 1 if t.group(1) == "+" else -1
        mult = int(t.group(2) or 1)
        for el, n in parse_formula(t.group(3)).items():
            delta[el] = delta.get(el, 0) + sign * mult * n
    if pos != len(body):
        raise ValueError(f"unparseable adduct: {name!r}")
    return Adduct(name, n_mol, tuple(sorted((e, n) for e, n in delta.items() if n)), charge)


def neutral_mass(precursor_mz: float, adduct: str) -> float:
    return parse_adduct(adduct).neutral_mass(precursor_mz)


def ion_mz(mass: float, adduct: str) -> float:
    return parse_adduct(adduct).ion_mz(mass)


def ppm(observed: float, theoretical: float) -> float:
    return (observed - theoretical) / theoretical * 1e6


@dataclass(frozen=True)
class MassTol:
    """Shared tolerances. Features take these as parameters; never hard-code.

    The fragment defaults (10 ppm with a 3 mDa floor) are the values every feature was
    verified at. F2 proposed 8 ppm; the comparison of 2026-10-10 on the sample
    (features.tools.build_features --fragment-ppm 8, then features.tools.audit --compare
    ppm8) kept 10 ppm: cf_ is flat (no feature moves by 0.005 in strength), pm_ gains a
    little (4 formula-level features by 0.006 to 0.011 of auc_all), but F2 only loses
    evidence: no detector gains a true positive, 4 of 559 are lost on the sample, 5 of
    1,945 on timsTOF carriers and 56 of 6,811 on other instruments, and halogen evidence
    drops from AUC 0.785 to 0.772 (weak isotope peaks have the largest mass error).
    """
    precursor_ppm: float = 10.0
    fragment_ppm: float = 10.0
    fragment_abs: float = 0.003      # Da floor for low m/z fragments
    precursor_offset_ppm: float = 0.0  # systematic (observed - theoretical) to subtract

    def fragment_window(self, mz: float) -> float:
        return max(self.fragment_abs, mz * self.fragment_ppm * 1e-6)


DEFAULT_TOL = MassTol()

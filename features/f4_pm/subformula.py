"""Formula-level peak explanation: which peaks have a sub-formula of the ion.

No bonds are broken here (that is F3's ``cf_``). A fragment ion is any
sub-composition of the precursor-ion composition; isomers therefore get
identical answers, and the features built on this rank formulas, not
structures.

Method. Enumerating every sub-formula of C55H90O25 is 56 x 91 x 26 = 132,496
rows; instead only the heavy-atom (non-hydrogen) grid is enumerated
(56 x 26 = 1,456 rows) and the hydrogen count is solved per peak: for a peak
at m/z p and a heavy-atom combination of mass m, the only hydrogen count that
can match is round((p + q*me - m) / mH). It is accepted when it lies in
[0, min(H available, valence bound)] and the residual is inside the fragment
tolerance window. One peak-by-grid matrix operation, no sorting.

Ideas (not code) from: MIST sub-formula labelling (Goldman et al. 2023,
github.com/samgoldman97/mist, MIT) - cross product of element counts with an
RDBE >= 0 filter and nearest-mass assignment; SIRIUS fragmentation-tree
scoring (Boecker and Duehrkop 2016, J Cheminform 8:5, CC BY 4.0) - which
losses are implausible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from features.common import chem

MH = chem.MONO["H"]

# Elements that count as monovalent in the ring-and-double-bond sum. chem.rdbe
# covers H and the halogens; alkali metals are monovalent too and occur in
# [M+Na]+ / [M+K]+ ion compositions, so they are handled here.
_MONOVALENT = ("F", "Cl", "Br", "I", "Na", "K", "Li")
_TRIVALENT = ("N", "P", "B")
_TETRAVALENT = ("C", "Si")

# Closed-shell by valence arithmetic but not seen as neutral losses (SIRIUS).
IMPLAUSIBLE_LOSSES = frozenset({"C2O", "C4O", "C3H2", "C5H2", "C7H2"})

# Element classes for "this peak needs element X" statistics.
ELEMENT_CLASSES = {
    "hetero": lambda el: el not in ("C", "O", "Na", "K"),
    "n": lambda el: el == "N",
    "sp": lambda el: el in ("S", "P"),
    "hal": lambda el: el in ("F", "Cl", "Br", "I"),
}

# Tiers of an explanation, best first.
TIER_EE_SENSIBLE = 0    # even-electron fragment, plausible closed-shell complementary loss
TIER_EE_OTHER = 1       # even-electron fragment, loss fails the plausibility rules
TIER_OE = 2             # odd-electron (radical) fragment
TIER_NONE = 9


def hill(comp: dict[str, int]) -> str:
    """Canonical formula string (C, H, then alphabetical) for lookups."""
    keys = [k for k in ("C", "H") if comp.get(k, 0) > 0]
    keys += sorted(k for k, v in comp.items() if v > 0 and k not in ("C", "H"))
    return "".join(k + (str(comp[k]) if comp[k] != 1 else "") for k in keys)


_IMPLAUSIBLE_KEYS = frozenset(hill(chem.parse_formula(f)) for f in IMPLAUSIBLE_LOSSES)


def ion_rdbe(comp: dict[str, int]) -> float:
    """Rings plus double bonds with alkali metals counted as monovalent.

    chem.rdbe has counted Na, K and Li as monovalent since 2026-10-09 (orchestrator fix).
    """
    return chem.rdbe(comp)


def sensible_loss(loss: dict[str, int]) -> bool:
    """A plausible closed-shell neutral loss: integer RDBE >= 0, not carbon-only,
    not nitrogen-only, not on the SIRIUS implausible list. An empty loss (the
    precursor itself) counts as sensible."""
    loss = {k: v for k, v in loss.items() if v > 0}
    if not loss:
        return True
    r = ion_rdbe(loss)
    if r < 0 or abs(r - round(r)) > 1e-9:
        return False
    return set(loss) not in ({"C"}, {"N"}) and hill(loss) not in _IMPLAUSIBLE_KEYS


@dataclass(frozen=True)
class Grid:
    """Heavy-atom sub-compositions of one ion composition."""
    elements: tuple            # heavy elements, in column order
    counts: np.ndarray         # [n, n_el] int16
    mass: np.ndarray           # [n] heavy-atom mass
    rdbe0: np.ndarray          # [n] RDBE with zero hydrogens
    n_h: int                   # hydrogens available in the ion
    full: np.ndarray           # [n_el] heavy counts of the whole ion
    total_rdbe: float          # RDBE of the whole ion
    charge_sign: int           # +1 / -1
    uses: dict                 # class name -> [n] bool, row contains an element of the class
    loss_cache: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def size(self) -> int:
        return len(self.mass)


def _freeze(comp: dict[str, int]) -> tuple:
    return tuple(sorted((k, int(v)) for k, v in comp.items() if v))


@lru_cache(maxsize=2048)
def _grid_cached(frozen: tuple, charge_sign: int) -> Grid:
    comp = dict(frozen)
    elements = tuple(k for k in comp if k != "H")
    full = np.array([comp[k] for k in elements], dtype=np.int16)
    axes = [np.arange(n + 1, dtype=np.int16) for n in full]
    if axes:
        mesh = np.meshgrid(*axes, indexing="ij")
        counts = np.stack([m.ravel() for m in mesh], axis=1)
    else:
        counts = np.zeros((1, 0), dtype=np.int16)
    n = len(counts)
    masses = np.array([chem.MONO[k] for k in elements])
    mass = counts @ masses if elements else np.zeros(1)
    w = np.array([1.0 if k in _TETRAVALENT else 0.5 if k in _TRIVALENT
                  else -0.5 if k in _MONOVALENT else 0.0 for k in elements])
    rdbe0 = (counts @ w if elements else np.zeros(1)) + 1.0
    uses = {}
    for name, member in ELEMENT_CLASSES.items():
        cols = np.array([member(k) for k in elements], dtype=bool)
        uses[name] = (counts[:, cols] > 0).any(axis=1) if cols.any() else np.zeros(n, bool)
    return Grid(elements, counts, mass, rdbe0, int(comp.get("H", 0)), full,
                ion_rdbe(comp), charge_sign, uses)


def grid_for(ion_comp: dict[str, int], charge_sign: int) -> Grid | None:
    """Grid for a precursor-ion composition; None when the ion cannot exist
    (a negative element count, e.g. [M-H2O+H]+ of a formula without oxygen)."""
    if any(v < 0 for v in ion_comp.values()) or not any(v > 0 for v in ion_comp.values()):
        return None
    return _grid_cached(_freeze(ion_comp), 1 if charge_sign >= 0 else -1)


@dataclass
class Assignment:
    """Best explanation per peak (arrays aligned with the peaks passed in)."""
    tier: np.ndarray           # TIER_* (TIER_NONE when unexplained)
    resid: np.ndarray          # observed - theoretical m/z of the chosen explanation, Da
    n_expl: np.ndarray         # sub-formulas inside the window
    rdbe: np.ndarray           # RDBE of the chosen fragment ion
    need: dict                 # class -> bool: every explanation contains the class
    row: np.ndarray            # grid row of the chosen explanation (-1 when none)
    h: np.ndarray              # hydrogen count of the chosen explanation

    @property
    def explained(self) -> np.ndarray:
        return self.tier < TIER_NONE


def _loss_sensible(grid: Grid, rows: np.ndarray, hs: np.ndarray) -> np.ndarray:
    out = np.zeros(len(rows), dtype=bool)
    for i, (r, h) in enumerate(zip(rows.tolist(), hs.tolist())):
        key = (r, h)
        hit = grid.loss_cache.get(key)
        if hit is None:
            loss = {el: int(grid.full[k] - grid.counts[r, k]) for k, el in enumerate(grid.elements)}
            loss["H"] = grid.n_h - h
            hit = sensible_loss(loss)
            if len(grid.loss_cache) > 50_000:
                grid.loss_cache.clear()
            grid.loss_cache[key] = hit
        out[i] = hit
    return out


def _match(grid: Grid, mz: np.ndarray, window: np.ndarray):
    """(h, resid, ok) matrices, peaks by grid rows."""
    q = grid.charge_sign
    rmin = -0.5 if q > 0 else 0.0
    hmax = np.minimum(grid.n_h, np.floor(2.0 * (grid.rdbe0 - rmin) + 1e-9))
    target = mz[:, None] + q * chem.ELECTRON - grid.mass[None, :]
    h = np.rint(target / MH)
    resid = target - h * MH
    ok = (h >= 0) & (h <= hmax[None, :]) & (np.abs(resid) <= window[:, None])
    return h, resid, ok


def explained_only(grid: Grid | None, mz: np.ndarray, window: np.ndarray,
                   chunk: int = 1_000_000) -> np.ndarray:
    """True per m/z value when any sub-formula lies inside the window."""
    mz = np.asarray(mz, dtype=np.float64)
    out = np.zeros(len(mz), dtype=bool)
    if grid is None or len(mz) == 0:
        return out
    step = max(1, chunk // max(1, grid.size))
    for a in range(0, len(mz), step):
        b = min(len(mz), a + step)
        out[a:b] = _match(grid, mz[a:b], window[a:b])[2].any(axis=1)
    return out


def assign(grid: Grid | None, mz: np.ndarray, window: np.ndarray,
           chunk: int = 1_000_000) -> Assignment:
    """Explain each peak by a sub-formula of the grid's ion, or not at all.

    window is the half-width in Da per peak. Among sub-formulas inside the
    window the choice is: even-electron before odd-electron, then smallest
    absolute mass error. Valence bounds: RDBE >= -0.5 for cations, >= 0 for
    anions.
    """
    mz = np.asarray(mz, dtype=np.float64)
    window = np.asarray(window, dtype=np.float64)
    n = len(mz)
    out = Assignment(np.full(n, TIER_NONE, np.int8), np.full(n, np.nan), np.zeros(n, np.int32),
                     np.full(n, np.nan), {k: np.zeros(n, bool) for k in ELEMENT_CLASSES},
                     np.full(n, -1, np.int64), np.full(n, -1, np.int64))
    if n == 0 or grid is None:
        return out
    step = max(1, chunk // max(1, grid.size))
    for a in range(0, n, step):
        b = min(n, a + step)
        h, resid, ok = _match(grid, mz[a:b], window[a:b])
        hit = ok.any(axis=1)
        if not hit.any():
            continue
        out.n_expl[a:b] = ok.sum(axis=1)
        for name, uses in grid.uses.items():
            out.need[name][a:b] = hit & ~(ok & ~uses[None, :]).any(axis=1)
        r = grid.rdbe0[None, :] - 0.5 * h
        even = np.abs(np.mod(2.0 * r, 2.0) - 1.0) < 1e-6          # half-integer RDBE
        cost = np.where(ok, np.abs(resid) + np.where(even, 0.0, 10.0), np.inf)
        best = np.argmin(cost, axis=1)
        idx = np.nonzero(hit)[0]
        bj = best[idx]
        bh = h[idx, bj].astype(np.int64)
        out.row[a + idx] = bj
        out.h[a + idx] = bh
        out.rdbe[a + idx] = r[idx, bj]
        out.resid[a + idx] = resid[idx, bj]
        ee = even[idx, bj]
        tier = np.full(len(idx), TIER_OE, np.int8)
        if ee.any():
            sens = _loss_sensible(grid, bj[ee], bh[ee])
            tier[ee] = np.where(sens, TIER_EE_SENSIBLE, TIER_EE_OTHER)
        out.tier[a + idx] = tier
    return out


def fragment_formula(grid: Grid, row: int, h: int) -> str:
    """Formula string of a chosen explanation (for tests and debugging)."""
    comp = {el: int(grid.counts[row, k]) for k, el in enumerate(grid.elements)}
    comp["H"] = int(h)
    return hill({k: v for k, v in comp.items() if v > 0})

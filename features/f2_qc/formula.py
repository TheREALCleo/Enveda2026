"""Candidate-free sub-formula decomposition of a fragment m/z.

Bounded enumeration of CHNOPS ion formulas (optionally one Na or K for
cation-adduct spectra) whose m/z lies inside the fragment window. It answers
only questions that need no candidate: is there any explanation, is there a
CHO-only one, does every explanation need N (or S / P), and what are the
smallest N, O and C counts any explanation uses.

Limits (m/z <= 300): C 0-25, H solved, N 0-6, O 0-12, P 0-1, S 0-2.
Chemical filters on an ion of charge sign s:
  H <= 2C + N + P + 2 + s        (saturation, one proton more or less)
  RDBE = C - H/2 + (N+P)/2 + 1 >= -0.5 and <= 0.75 C + N + 2.5
  N <= 1.3 C + 2,  O <= 1.2 C + 2 + 4 (S + P),  C >= 1 unless the ion is lighter than 100 Da
The ratio limits follow the 'common range' of Kind & Fiehn's Seven Golden
Rules (BMC Bioinformatics 2007, CC BY 2.0) with offsets so that small ions
such as CH6N3+, CHO2- or HSO4- pass.

Radical (odd-electron) ions. Collision-induced fragments of electrospray ions
are mostly closed-shell, but radical ions do occur where conjugation
stabilises them. Two readings are kept, measured on the 400-molecule sample:
  * shares (is there a CHO-only / N-free / S,P-free explanation): a radical
    formula is admitted only with RDBE >= 4. AUC of the N-requiring share
    against nitrogen presence 0.954, against 0.924 with every radical admitted
    and 0.895 with none.
  * bounds (smallest N, O, C count of any explanation): every radical formula
    is admitted, the conservative choice. The N floor exceeds the true count
    in 10 of 390 molecules, against 17 with the RDBE >= 4 rule and 66 with
    closed-shell formulas only.
Cost: about 0.1 ms per peak.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from features.common import chem

MAX_MZ = 300.0
C_MAX, N_MAX, O_MAX, P_MAX, S_MAX = 25, 6, 12, 1, 2
_H = chem.MONO["H"]
RADICAL_MIN_RDBE = 4.0       # for the share flags; the bounds admit every radical

_n, _o, _p, _s = np.meshgrid(np.arange(N_MAX + 1), np.arange(O_MAX + 1), np.arange(P_MAX + 1),
                             np.arange(S_MAX + 1), indexing="ij")
_HET = np.stack([_n.ravel(), _o.ravel(), _p.ravel(), _s.ravel()], axis=1)          # (K, 4)
_HET_MASS = _HET @ np.array([chem.MONO["N"], chem.MONO["O"], chem.MONO["P"], chem.MONO["S"]])
_C = np.arange(C_MAX + 1)
_BASE = _C[:, None] * chem.MONO["C"] + _HET_MASS[None, :]                         # (C, K)
_NN, _OO, _PP, _SS = (_HET[:, i][None, :] for i in range(4))
_CC = _C[:, None]


@dataclass(frozen=True)
class Explanation:
    n_formulas: int      # formulas inside the window (radicals only with RDBE >= RADICAL_MIN_RDBE)
    cho: bool            # some such explanation uses C, H, O only
    n_free: bool         # some such explanation has no nitrogen
    sp_free: bool        # some such explanation has neither sulfur nor phosphorus
    min_n: int           # smallest N count over every formula, all radicals admitted (-1 when none)
    min_o: int
    min_c: int
    unique: tuple        # (C, H, N, O, P, S) when exactly one formula fits, else ()


EMPTY = Explanation(0, False, False, False, -1, -1, -1, ())


def explain(mz: float, sign: int, half_width: float, metal: str = "") -> Explanation:
    """Enumerate the formulas of a singly charged ion at `mz` (sign +1 or -1).

    `metal` ('Na' or 'K') additionally allows one such atom, counted like a
    hydrogen for valence, for fragments of sodiated or potassiated precursors.
    """
    if not np.isfinite(mz) or mz > MAX_MZ or mz <= 0 or sign == 0:
        return EMPTY
    total = mz + sign * chem.ELECTRON          # sum of atomic masses of the ion
    parts = []
    for x in ((0, 1) if metal else (0,)):
        rem = total - _BASE - (x * chem.MONO[metal] if x else 0.0)
        h = np.rint(rem / _H)
        ok = (np.abs(rem - h * _H) <= half_width) & (h >= 0)
        if not ok.any():
            continue
        heff = h + x
        rdbe = _CC - heff / 2.0 + (_NN + _PP) / 2.0 + 1.0
        ok &= heff <= 2 * _CC + _NN + _PP + 2 + sign
        ok &= (rdbe >= -0.5) & (rdbe <= 0.75 * _CC + _NN + 2.5)
        ok &= (_NN <= 1.3 * _CC + 2) & (_OO <= 1.2 * _CC + 2 + 4 * (_SS + _PP))
        if mz >= 100.0:
            ok &= _CC >= 1
        if not ok.any():
            continue
        ci, ki = np.nonzero(ok)
        # a radical (odd-electron) ion has integer RDBE: H + N + P is even
        strict = ((heff + _NN + _PP) % 2 == 1) | (rdbe >= RADICAL_MIN_RDBE)
        parts.append((ci, _HET[ki, 0], _HET[ki, 1], _HET[ki, 2], _HET[ki, 3], h[ci, ki].astype(int),
                      strict[ci, ki]))
    if not parts:
        return EMPTY
    c, n, o, p, s, h, strict = (np.concatenate(a) for a in zip(*parts))
    bounds = (int(n.min()), int(o.min()), int(c.min()))
    if not strict.any():
        return Explanation(0, False, False, False, *bounds, ())
    cs, ns, os_, ps, ss, hs = (a[strict] for a in (c, n, o, p, s, h))
    unique = (int(cs[0]), int(hs[0]), int(ns[0]), int(os_[0]), int(ps[0]), int(ss[0])) if cs.size == 1 else ()
    return Explanation(int(cs.size), bool(((ns == 0) & (ps == 0) & (ss == 0)).any()), bool((ns == 0).any()),
                       bool(((ps == 0) & (ss == 0)).any()), *bounds, unique)

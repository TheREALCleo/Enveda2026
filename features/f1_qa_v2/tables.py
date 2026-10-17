"""Learnt cleavage tables: how often an event of a given type shows up in a spectrum, for the right structure
and for a wrong same-formula one, per acquisition condition (energy band x ion class, observe.py).

Two tables, both counted from labelled training spectra (fit_tables.py):

    true    events of the spectrum's own structure S, scored against S's spectrum
    decoy   events of one same-formula training isomer D of S (D != S by metric key), against the same spectrum

Each holds, per (fine event type, condition), counts of the three outcomes (absent, weak, strong). Coarse
and condition-level counts are sums over fine types. Probabilities are shrunk level by level:

    p_glob   = (n_glob + 1) / (N_glob + 3)
    p_coarse = (n_coarse + K * p_glob) / (N_coarse + K)
    p_fine   = (n_fine + K * p_coarse) / (N_fine + K)            K = SHRINK pseudo-counts

LEAKAGE. Every structure's contribution is stored, so it can be removed exactly: `Tables.lookup(..., hidden=
[keys])` subtracts, at every level before shrinking, the counts of
    true table   every record of a hidden structure's own spectra;
    decoy table  every record of a hidden structure's own spectra, AND every record in which a hidden structure
                 served as the decoy D of another structure's spectra (each record removed once).
The second decoy clause matters: without it a training structure's rare bond types get decoy rates from its
own use as a decoy, which COCONUT and PubChem candidates never get, and in validation the truth is always a
training structure. Callers hide the candidate itself (self-exclusion, so a candidate that happens to be a
training structure is scored like one that is not) and, in a labelled evaluation, the group's true structure
(the harness's class2 rule: every row of the truth's metric key, in every library).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from features.f1_qa_v2.observe import N_COND

SHRINK = 20.0
EPS = 1e-4


@dataclass
class Contrib:
    keys: np.ndarray          # sorted structure keys (str)
    ptr: np.ndarray           # int64, len(keys) + 1
    fine: np.ndarray          # int32 fine type id
    cond: np.ndarray          # int8
    cnt: np.ndarray           # int32 [rows, 3]
    dkeys: np.ndarray | None = None   # decoy table only: the decoy D used for each owner key ('' if none)

    def rows_of(self, key: str):
        i = int(np.searchsorted(self.keys, key))
        if i >= len(self.keys) or self.keys[i] != key:
            return None
        lo, hi = int(self.ptr[i]), int(self.ptr[i + 1])
        if hi == lo:
            return None
        return self.fine[lo:hi], self.cond[lo:hi], self.cnt[lo:hi]


class Tables:
    def __init__(self, fine_vocab, coarse_vocab, fine2coarse, true_fine, decoy_fine, contrib_true: Contrib,
                 contrib_decoy: Contrib, meta: dict | None = None):
        self.fine_vocab = list(fine_vocab)
        self.coarse_vocab = list(coarse_vocab)
        self.fine_id = {s: i for i, s in enumerate(self.fine_vocab)}
        self.coarse_id = {s: i for i, s in enumerate(self.coarse_vocab)}
        self.fine2coarse = np.asarray(fine2coarse, dtype=np.int64)
        self.fine = {"true": np.asarray(true_fine, dtype=np.float64), "decoy": np.asarray(decoy_fine, dtype=np.float64)}
        self.coarse, self.glob = {}, {}
        for k, t in self.fine.items():
            c = np.zeros((len(self.coarse_vocab), N_COND, 3))
            np.add.at(c, self.fine2coarse, t)
            self.coarse[k] = c
            self.glob[k] = t.sum(axis=0)
        self.contrib = {"true": contrib_true, "decoy": contrib_decoy}
        self.meta = meta or {}
        self._sub_cache: dict = {}
        self._by_decoy: dict | None = None

    # ------------------------------------------------------------------ hiding
    def _owners_as_decoy(self, key: str) -> list:
        """Owner structures whose decoy-table records used `key` as the decoy D."""
        if self._by_decoy is None:
            c = self.contrib["decoy"]
            self._by_decoy = {}
            if c.dkeys is not None:
                for s_key, d_key in zip(np.asarray(c.keys).tolist(), np.asarray(c.dkeys).tolist()):
                    if d_key:
                        self._by_decoy.setdefault(d_key, []).append(s_key)
        return self._by_decoy.get(key, [])

    def _owner_sub(self, kind: str, owner: str):
        """(fine keys, fine counts, coarse keys, coarse counts, glob [N_COND, 3]) of one owner's records in one
        table, or None. Keys are id * N_COND + condition, sorted, for vectorised lookup."""
        ck = (kind, owner)
        if ck in self._sub_cache:
            return self._sub_cache[ck]
        rows = self.contrib[kind].rows_of(owner)
        res = None
        if rows is not None:
            f, cond, cnt = rows
            f = np.asarray(f, dtype=np.int64)
            cond = np.asarray(cond, dtype=np.int64)
            cnt = np.asarray(cnt, dtype=np.float64)
            g = np.zeros((N_COND, 3))
            np.add.at(g, cond, cnt)
            parts = []
            for ids in (f, self.fine2coarse[f]):
                k = ids * N_COND + cond
                uk, inv = np.unique(k, return_inverse=True)
                v = np.zeros((len(uk), 3))
                np.add.at(v, inv, cnt)
                parts.extend([uk, v])
            res = (*parts, g)
        if len(self._sub_cache) > 40000:
            self._sub_cache.clear()
        self._sub_cache[ck] = res
        return res

    def hidden_owners(self, hidden) -> dict:
        """{kind: sorted owners whose records are removed} for a set of hidden structure keys."""
        h = sorted({k for k in hidden if k})
        dec = set(h)
        for k in h:
            dec.update(self._owners_as_decoy(k))
        return {"true": h, "decoy": sorted(dec)}

    @staticmethod
    def _take(keys: np.ndarray, vals: np.ndarray, q: np.ndarray) -> np.ndarray:
        """vals at keys == q (0 where absent); q may contain negatives (unknown ids)."""
        out = np.zeros((len(q), 3))
        if len(keys) == 0:
            return out
        i = np.searchsorted(keys, q)
        i = np.minimum(i, len(keys) - 1)
        hit = (keys[i] == q) & (q >= 0)
        out[hit] = vals[i[hit]]
        return out

    # ------------------------------------------------------------------ lookup
    def ids(self, fine_types, coarse_types):
        f = np.array([self.fine_id.get(s, -1) for s in fine_types], dtype=np.int64)
        c = np.array([self.coarse_id.get(s, -1) for s in coarse_types], dtype=np.int64)
        known = f >= 0
        c[known] = self.fine2coarse[f[known]]
        return f, c

    def lookup(self, f: np.ndarray, c: np.ndarray, cond: int, hidden=()) -> dict:
        """{kind: probabilities [events, 3]} for events with fine ids f and coarse ids c in one condition."""
        owners = self.hidden_owners(hidden)
        out = {}
        for kind in ("true", "decoy"):
            subs = [x for x in (self._owner_sub(kind, o) for o in owners[kind]) if x is not None]
            nf = np.zeros((len(f), 3))
            nc = np.zeros((len(f), 3))
            kf, kc = f >= 0, c >= 0
            nf[kf] = self.fine[kind][f[kf], cond]
            nc[kc] = self.coarse[kind][c[kc], cond]
            ng = self.glob[kind][cond].copy()
            for fk, fv, ck, cv, g in subs:
                ng = ng - g[cond]
                nf -= self._take(fk, fv, np.where(kf, f * N_COND + cond, -1))
                nc -= self._take(ck, cv, np.where(kc, c * N_COND + cond, -1))
            ng = np.maximum(ng, 0)
            nf = np.maximum(nf, 0)
            nc = np.maximum(nc, 0)
            pg = (ng + 1.0) / (ng.sum() + 3.0)
            pc = (nc + SHRINK * pg) / (nc.sum(axis=1, keepdims=True) + SHRINK)
            pf = (nf + SHRINK * pc) / (nf.sum(axis=1, keepdims=True) + SHRINK)
            out[kind] = np.clip(pf, EPS, 1.0)
        return out

    # ------------------------------------------------------------------ io
    def save(self, d: Path) -> None:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "tables.npz", fine2coarse=self.fine2coarse, true_fine=self.fine["true"].astype(np.float32),
                 decoy_fine=self.fine["decoy"].astype(np.float32))
        for kind, c in self.contrib.items():            # plain .npy so workers can memory-map them
            for name, arr in (("keys", np.asarray(c.keys, dtype="<U14")), ("ptr", c.ptr), ("fine", c.fine),
                              ("cond", c.cond), ("cnt", c.cnt)):
                np.save(d / f"contrib_{kind}_{name}.npy", np.ascontiguousarray(arr))
            if c.dkeys is not None:
                np.save(d / f"contrib_{kind}_dkeys.npy", np.asarray(c.dkeys, dtype="<U14"))
        (d / "vocab.json").write_text(json.dumps({"fine": self.fine_vocab, "coarse": self.coarse_vocab}),
                                      encoding="utf-8")
        (d / "meta.json").write_text(json.dumps(self.meta, indent=2, sort_keys=True, default=str), encoding="utf-8")

    @classmethod
    def load(cls, d: Path, mmap: bool = True) -> "Tables":
        d = Path(d)
        z = np.load(d / "tables.npz")
        voc = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        cons = {}
        mode = "r" if mmap else None
        for kind in ("true", "decoy"):
            arr = {n: np.load(d / f"contrib_{kind}_{n}.npy", mmap_mode=mode) for n in ("keys", "ptr", "fine", "cond", "cnt")}
            dk = d / f"contrib_{kind}_dkeys.npy"
            cons[kind] = Contrib(arr["keys"], arr["ptr"], arr["fine"], arr["cond"], arr["cnt"],
                                 np.load(dk) if dk.exists() else None)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
        return cls(voc["fine"], voc["coarse"], z["fine2coarse"], z["true_fine"], z["decoy_fine"], cons["true"],
                   cons["decoy"], meta)


def assemble(parts: list[dict], meta: dict | None = None, key_vocab=None) -> Tables:
    """Merge worker partials into Tables.

    Each part: {'fine': [str], 'coarse': [str] (coarse type of each fine type),
                'true': (s_keys [str], fine_local int, cond int, cnt [n,3]), 'decoy': same}
    where s_keys holds the owning structure (the spectrum's structure S) of each row: strings, or, when
    `key_vocab` (sorted array of every structure key) is given, int indices into it (less memory at full scale).
    """
    fine_vocab, coarse_vocab, f2c = {}, {}, {}
    for p in parts:
        for fs, cs in zip(p["fine"], p["coarse"]):
            if cs not in coarse_vocab:
                coarse_vocab[cs] = len(coarse_vocab)
            if fs not in fine_vocab:
                fine_vocab[fs] = len(fine_vocab)
                f2c[fine_vocab[fs]] = coarse_vocab[cs]
    nf = len(fine_vocab)
    tabs, cons = {}, {}
    for kind in ("true", "decoy"):
        t = np.zeros((nf, N_COND, 3), dtype=np.float64)
        keys, fids, conds, cnts = [], [], [], []
        for p in parts:
            s_keys, fl, cond, cnt = p[kind]
            if len(fl) == 0:
                continue
            remap = np.array([fine_vocab[s] for s in p["fine"]], dtype=np.int64)
            fg = remap[np.asarray(fl, dtype=np.int64)]
            np.add.at(t, (fg, np.asarray(cond, dtype=np.int64)), np.asarray(cnt, dtype=np.float64))
            keys.append(np.asarray(s_keys, dtype=np.int64 if key_vocab is not None else str))
            fids.append(fg.astype(np.int32))
            conds.append(np.asarray(cond, dtype=np.int8))
            cnts.append(np.asarray(cnt, dtype=np.int32))
        tabs[kind] = t
        if keys:
            k = np.concatenate(keys)
            order = np.argsort(k, kind="stable")
            k, fi, co, cn = k[order], np.concatenate(fids)[order], np.concatenate(conds)[order], np.concatenate(cnts)[order]
            uk, start = np.unique(k, return_index=True)
            ptr = np.append(start, len(k)).astype(np.int64)
            if key_vocab is not None:
                uk = np.asarray(key_vocab)[uk]          # sorted ids of a sorted vocabulary stay sorted
            cons[kind] = Contrib(uk, ptr, fi, co, cn)
        else:
            cons[kind] = Contrib(np.zeros(0, dtype=str), np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int32),
                                 np.zeros(0, dtype=np.int8), np.zeros((0, 3), dtype=np.int32))
    fv = sorted(fine_vocab, key=fine_vocab.get)
    cv = sorted(coarse_vocab, key=coarse_vocab.get)
    return Tables(fv, cv, np.array([f2c[i] for i in range(nf)], dtype=np.int64), tabs["true"], tabs["decoy"],
                  cons["true"], cons["decoy"], meta)

"""Load and parse the data files the report draws on.

Nothing is typed in here that belongs to the content: every table and number comes out of a
file, and a changed file changes the report.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from . import mdhtml
from .mdhtml import plain, parse_tables
from .sources import Inputs

FAMS = ["f1_qa", "f2_qc", "f3_cs", "f3_cf", "f4_pm", "f5_pl"]
PREFIX = {"f1_qa": "qa", "f2_qc": "qc", "f3_cs": "cs", "f3_cf": "cf", "f4_pm": "pm", "f5_pl": "pl"}
STATUS_LABEL = {"verified_local": "ranker", "interface": "interface", "dropped": "dropped"}


def num(x):
    """Float from a table cell such as '+0.547', '0.5%' or '1,234'; NaN when there is none."""
    s = plain(str(x)).replace(",", "").replace("+", "").replace("−", "-").strip()
    s = s.rstrip("%").strip()
    try:
        return float(s)
    except ValueError:
        return float("nan")


def find_table(text: str, *header_starts: str, contains: str | None = None) -> dict:
    """The first pipe table whose header cells begin with the given strings."""
    for t in parse_tables(text):
        h = [plain(c) for c in t["header"]]
        if len(h) >= len(header_starts) and all(h[i].startswith(s) for i, s in enumerate(header_starts)):
            if contains is None or contains in " ".join(h):
                return t
    raise LookupError(f"no table starting with {header_starts}")


def table_rows(t: dict) -> list[dict]:
    h = [plain(c) for c in t["header"]]
    return [dict(zip(h, r)) for r in t["rows"]]


class Data:
    def __init__(self, inp: Inputs):
        self.inp = inp
        self.led = pd.read_csv(inp["ledger_csv"].path, dtype=str, keep_default_na=False)
        self.led["prior"] = self.led["prior"].eq("True")
        self.led["needs_library"] = self.led["needs_library"].eq("True")
        self.audit = pd.read_csv(inp["audit_csv"].path)
        self.audit["needs_library"] = self.audit["needs_library"].astype(bool)
        self.ranker = self.led[self.led.status == "verified_local"]
        self.claims = self._claims()
        self.sourcing = self._sourcing()
        self.charter_families = table_rows(find_table(inp.text("ledger_md"), "Agent", "Family dir"))
        self.charter_state = table_rows(find_table(inp.text("ledger_md"), "Family", "Ranker features"))
        self.interface_cols = table_rows(find_table(inp.text("ledger_md"), "Column", "Producer"))
        self.charter_ownership = table_rows(find_table(inp.text("ledger_md"), "Question", "Owner"))
        self.calibration = inp.json("calibration")
        self.val_carriers = pd.read_csv(inp["val_carriers"].path)
        self.val_census = pd.read_csv(inp["val_census"].path)
        self.val_weights = pd.read_csv(inp["val_weights"].path)

    # ------------------------------------------------------------------ ledger helpers
    def count(self, fam=None, status=None, level=None, group=None) -> int:
        d = self.led
        if fam:
            d = d[d.family == fam]
        if status:
            d = d[d.status == status]
        if level:
            d = d[d.level == level]
        if group:
            d = d[d.group == group]
        return len(d)

    def audit_pairs(self) -> pd.DataFrame:
        return self.audit[self.audit.level == "pair"].copy()

    # ------------------------------------------------------------------ CLAIMS.md
    def _claims(self) -> list[dict]:
        out = []
        for ln in self.inp.text("claims_md").split("\n"):
            m = re.match(r"^- (\d{4}-\d{2}-\d{2}) (.+?) -> (.+?): (.*)$", ln)
            if m:
                out.append({"date": m.group(1), "from": m.group(2).strip(), "to": m.group(3).strip(), "text": m.group(4).strip()})
        return out

    # ------------------------------------------------------------------ LOOSE_ENDS.md
    def _sourcing(self) -> list[dict]:
        t = find_table(self.inp.text("loose_md"), "#", "Source", "Opened at")
        rows = []
        for r in t["rows"]:
            rows.append({"n": int(plain(r[0])), "source": r[1], "opened": r[2], "read": r[3], "depth": r[4], "licence": r[5], "verdict": r[6]})
        return rows

    def chemistry_table(self) -> dict:
        return find_table(self.inp.text("loose_md"), "Group", "Carriers", "timsTOF")


def depth_class(depth: str) -> str:
    """Group the free-text 'Depth' column of the sourcing table into four classes."""
    d = depth.lower().strip()
    if "abstract" in d or "record only" in d or "licence record" in d or "bibliographic" in d:
        return "Abstract or record only"
    if "not opened" in d or "nothing to open" in d or "could not verify" in d or d in ("", "-"):
        return "Not opened"
    if "full text" in d or "full thread" in d:
        return "Full text or full thread"
    return "Code, README or page"


def depth_label_order() -> list[str]:
    return ["Full text or full thread", "Code, README or page", "Abstract or record only", "Not opened"]


def parse_claim_pairs(claims: list[dict]) -> Counter:
    c = Counter()
    for cl in claims:
        c[(cl["from"], cl["to"])] += 1
    return c

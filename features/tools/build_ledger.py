"""Merge every family's specs.py into features/LEDGER.csv and check for overlap.

    python -m features.tools.build_ledger            # write the ledger, print a summary
    python -m features.tools.build_ledger --check    # exit 1 on any problem

Checks: spec validity, duplicate names, and likely semantic duplicates across
families (definitions that share most of their content words). The last one
only flags pairs for a human or the orchestrator to read; it does not decide.
"""
from __future__ import annotations

import csv
import importlib
import re
import sys
from collections import Counter
from pathlib import Path

from features.common.spec import FAMILIES, NOT_RANKER, FeatureSpec

LEDGER = Path(__file__).resolve().parents[1] / "LEDGER.csv"
COLUMNS = ["name", "family", "group", "level", "status", "definition", "example",
           "rationale", "source", "inputs", "preset", "missing", "norm", "needs_rdkit",
           "needs_library", "leakage", "cost", "prior", "notes"]
_STOP = set("the a an of to in and or for with by is are as at on from per each over "
            "that this it its be when which than then into within between".split())


def load_specs() -> tuple[list[FeatureSpec], list[str]]:
    specs, problems = [], []
    for family in FAMILIES:
        try:
            mod = importlib.import_module(f"features.{family}.specs")
        except ModuleNotFoundError as exc:
            if exc.name not in (f"features.{family}", f"features.{family}.specs"):
                problems.append(f"{family}: specs.py is not import-safe ({exc})")
            continue
        except Exception as exc:  # a family mid-edit must not hide the other families
            problems.append(f"{family}: specs.py failed to import ({type(exc).__name__}: {exc})")
            continue
        for spec in mod.SPECS:
            if spec.family != family:
                problems.append(f"{spec.name}: declared in {family} but family={spec.family}")
            specs.append(spec)
    return specs, problems


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_.+\-]+", text.lower()) if t not in _STOP and len(t) > 1}


def similar_pairs(specs, threshold=0.6):
    live = [s for s in specs if s.status != "dropped"]
    toks = [_tokens(s.definition) for s in live]
    out = []
    for i in range(len(live)):
        for j in range(i + 1, len(live)):
            if live[i].family == live[j].family or not toks[i] or not toks[j]:
                continue
            jac = len(toks[i] & toks[j]) / len(toks[i] | toks[j])
            if jac >= threshold:
                out.append((jac, live[i].name, live[j].name))
    return sorted(out, reverse=True)


def main(argv):
    specs, problems = load_specs()
    for spec in specs:
        problems += spec.problems()
    for name, n in Counter(s.name for s in specs).items():
        if n > 1:
            problems.append(f"duplicate feature name: {name} ({n}x)")

    with LEDGER.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for spec in sorted(specs, key=lambda s: (s.family, s.group, s.name)):
            writer.writerow({k: spec.row()[k] for k in COLUMNS})

    live = [s for s in specs if s.status not in NOT_RANKER]
    n_interface = sum(s.status == "interface" for s in specs)
    n_dropped = sum(s.status == "dropped" for s in specs)
    print(f"{len(live)} ranker features ({n_interface} interface-only, {n_dropped} dropped) -> {LEDGER.name}")
    for family in FAMILIES:
        fam = [s for s in specs if s.family == family]
        by_status = dict(Counter(s.status for s in fam))
        print(f"  {family}: {sum(s.status not in NOT_RANKER for s in fam):4d}  {by_status}")
    pairs = similar_pairs(specs)
    if pairs:
        print(f"{len(pairs)} cross-family pairs with similar definitions (read these):")
        for jac, a, b in pairs[:40]:
            print(f"  {jac:.2f}  {a}  <->  {b}")
    if problems:
        print(f"{len(problems)} problems:")
        for p in problems[:80]:
            print("  " + p)
    return 1 if (problems and "--check" in argv) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

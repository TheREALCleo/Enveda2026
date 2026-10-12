"""Where the report finds its inputs, and a registry of every number the text uses.

Every input file is read here, once, and hashed. `Facts` holds the numbers that the
narrative quotes: each one is either computed from a data file or taken out of a
source document with a regular expression. If a pattern no longer matches, the
build fails, so a changed document cannot leave a stale number in the report.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class Doc:
    key: str
    rel: str                       # label shown to the reader, for example features/LEDGER.md
    path: Path | None
    title: str = ""
    group: str = ""
    appendix: bool = False
    note: str = ""                 # extra provenance note for the appendix banner
    _text: str | None = field(default=None, repr=False)
    _bytes: bytes | None = field(default=None, repr=False)

    @property
    def exists(self) -> bool:
        return self.path is not None and self.path.is_file()

    def raw(self) -> bytes:
        if self._bytes is None:
            self._bytes = self.path.read_bytes() if self.exists else b""
        return self._bytes

    @property
    def text(self) -> str:
        if self._text is None:
            self._text = self.raw().decode("utf-8").replace("\r\n", "\n") if self.exists else ""
        return self._text

    @property
    def size(self) -> int:
        return len(self.raw())

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw()).hexdigest() if self.exists else ""


def find_research_dir(explicit: str | None = None) -> Path | None:
    """The folder holding the earlier research reports. Walks up from the repository."""
    if explicit:
        p = Path(explicit)
        return p if (p / "README.md").is_file() else None
    for base in (REPO_ROOT, *REPO_ROOT.parents):
        cand = base / "Research"
        if (cand / "README.md").is_file():
            return cand
    return None


class Inputs:
    """All input files, by key."""

    def __init__(self, research_dir: str | None = None, repo: Path = REPO_ROOT):
        self.repo = repo
        self.research_dir = find_research_dir(research_dir)
        self.main_root = self.research_dir.parent if self.research_dir else None
        self.docs: dict[str, Doc] = {}
        R = repo

        def add(key, rel, path, title="", group="", appendix=False, note=""):
            self.docs[key] = Doc(key, rel, path, title, group, appendix, note)

        g_comp = "Competition documents (repository copies)"
        add("agents", "AGENTS.md", R / "AGENTS.md", "Project instructions", g_comp, True)
        add("competition", "competition.md", R / "competition.md", "Competition reference", g_comp, True)
        add("data", "data.md", R / "data.md", "Data reference", g_comp, True)
        add("discussion", "discussion.md", R / "discussion.md", "Discussion evidence", g_comp, True)
        add("manifest", "data-manifest.json", R / "data-manifest.json")

        g_res = "Earlier research (main checkout)"
        rd = self.research_dir
        add("res_readme", "Research/README.md", rd / "README.md" if rd else None, "Research synthesis", g_res, True)
        add("res_c1", "Research/class-1-public-spectra.md", rd / "class-1-public-spectra.md" if rd else None,
            "Research, class 1: public spectra", g_res, True)
        add("res_c2", "Research/class-2-known-structure.md", rd / "class-2-known-structure.md" if rd else None,
            "Research, class 2: known structure", g_res, True)
        add("res_c3", "Research/class-3-novel-structure.md", rd / "class-3-novel-structure.md" if rd else None,
            "Research, class 3: novel structure", g_res, True)
        mr = self.main_root
        add("ext_data", "external-data.md", mr / "external-data.md" if mr else None, "External data reference", g_res, True)
        # The main checkout holds newer, uncommitted copies of three documents; keep them when they differ.
        for key, name, title in (("main_competition", "competition.md", "Competition reference, main checkout copy"),
                                 ("main_data", "data.md", "Data reference, main checkout copy"),
                                 ("main_discussion", "discussion.md", "Discussion evidence, main checkout copy")):
            p = mr / name if mr else None
            same = p is not None and p.is_file() and (R / name).is_file() and p.read_bytes() == (R / name).read_bytes()
            use = p if (p is not None and p.is_file() and not same) else None
            add(key, f"(main checkout)/{name}", use, title, g_res, True,
                "This is the copy in the main checkout. It has edits that are not committed, and it differs from the repository copy.")

        g_feat = "Feature charter and logs"
        add("ledger_md", "features/LEDGER.md", R / "features/LEDGER.md", "Feature ledger: charter", g_feat, True)
        add("claims_md", "features/CLAIMS.md", R / "features/CLAIMS.md", "Boundary claims log", g_feat, True)
        add("loose_md", "features/LOOSE_ENDS.md", R / "features/LOOSE_ENDS.md",
            "Loose ends: sourcing and chemistry validation", g_feat, True)
        add("open_issues", "OPEN_ISSUES.md", R / "OPEN_ISSUES.md", "Open issues: decisions left to the owner", g_feat, True)
        add("ledger_csv", "features/LEDGER.csv", R / "features/LEDGER.csv")
        add("audit_csv", "features/AUDIT.csv", R / "features/AUDIT.csv")

        g_fam = "Family reports"
        for key, rel, title in (("f1", "f1_qa", "Family report: F1, acquisition and precursor (qa_)"),
                                ("f2", "f2_qc", "Family report: F2, chemical reading of fragments (qc_)"),
                                ("f3cs", "f3_cs", "Family report: F3, candidate descriptors (cs_)"),
                                ("f3cf", "f3_cf", "Family report: F3, in-silico fragmentation (cf_)"),
                                ("f4", "f4_pm", "Family report: F4, label-free consistency (pm_)"),
                                ("f5", "f5_pl", "Family report: F5, evidence from labelled rows (pl_)")):
            add(key, f"features/{rel}/REPORT.md", R / "features" / rel / "REPORT.md", title, g_fam, True)
        add("calibration", "features/f1_qa/calibration.json", R / "features/f1_qa/calibration.json")
        add("val_carriers", "features/f2_qc/validation_carriers.csv", R / "features/f2_qc/validation_carriers.csv")
        add("val_sources", "features/f2_qc/validation_sample_sources.csv", R / "features/f2_qc/validation_sample_sources.csv")
        add("val_census", "features/f3_cs/validation_census.csv", R / "features/f3_cs/validation_census.csv")
        add("val_weights", "features/f4_pm/validation_weights.csv", R / "features/f4_pm/validation_weights.csv")
        add("val_groups", "features/f4_pm/validation_map_groups.csv", R / "features/f4_pm/validation_map_groups.csv")

        g_exp = "Experiment harness"
        add("exp_readme", "experiments/README.md", R / "experiments/README.md", "Experiment harness runbook", g_exp, True)
        add("exp_yaml", "experiments/default.yaml", R / "experiments/default.yaml")

        # Optional, git-ignored, local files. The report uses them when present.
        add("build_info", "data/fe_sample/build_info.json", R / "data/fe_sample/build_info.json")
        add("audit_log", "data/fe_sample/audit.log", R / "data/fe_sample/audit.log")
        add("build_log", "data/fe_sample/build_class2.log", R / "data/fe_sample/build_class2.log")

    # ---------------------------------------------------------------- access
    def __getitem__(self, key: str) -> Doc:
        return self.docs[key]

    def text(self, key: str) -> str:
        d = self.docs[key]
        if not d.exists:
            raise FileNotFoundError(f"input '{key}' ({d.rel}) is not available")
        return d.text

    def has(self, key: str) -> bool:
        return self.docs[key].exists

    def appendix_docs(self) -> list[Doc]:
        return [d for d in self.docs.values() if d.appendix and d.exists]

    def grab(self, key: str, pattern: str, group: int | str = 1, flags: int = re.S) -> str:
        """Text matched by `pattern` in a document. Fails the build when it does not match."""
        m = re.search(pattern, self.text(key), flags)
        if not m:
            raise LookupError(f"pattern not found in {self.docs[key].rel}: {pattern!r}")
        return m.group(group)

    def json(self, key: str):
        return json.loads(self.text(key))


class Facts:
    """Numbers and short strings that the narrative uses, each with its origin."""

    def __init__(self):
        self.values: dict[str, object] = {}
        self.origin: dict[str, str] = {}

    def add(self, name: str, value, origin: str):
        if name in self.values and self.values[name] != value:
            raise KeyError(f"fact '{name}' defined twice with different values")
        self.values[name] = value
        self.origin[name] = origin
        return value

    def set(self, name: str, value, origin: str):
        self.values[name] = value
        self.origin[name] = origin

    def __getitem__(self, name):
        try:
            return self.values[name]
        except KeyError:
            raise KeyError(f"unknown fact '{name}'") from None

    def __contains__(self, name):
        return name in self.values

    def expand(self, template: str) -> str:
        """Replace {name} and {name:format} with fact values."""
        def one(m):
            name, spec = m.group(1), m.group(2)
            v = self[name]
            return format(v, spec) if spec else (f"{v:,}" if isinstance(v, int) and abs(v) >= 1000 else str(v))
        return re.sub(r"\{([A-Za-z_][\w.\-]*)(?::([^{}]*))?\}", one, template)

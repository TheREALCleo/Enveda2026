"""A mechanical check of the report narrative against the main rules of ASD-STE100.

What it enforces (a hard violation stops the build):
  * sentence length: at most 20 words in an instruction, at most 25 in a description
  * at most 6 sentences in a paragraph
  * no contractions, no Latin abbreviations, no semicolons, no "should/could/would/might/may"
  * no digit typed into a text template (numbers must come from the fact registry)
  * a few banned synonyms, so that one thing has one name

What it only reports, for a person to review: passive voice patterns, "-ing" words, words that
the standard does not approve, runs of words that may be noun clusters longer than three words.

It does NOT check the text against the official ASD-STE100 dictionary. Only a licensed checker does that.
"""
from __future__ import annotations

import re
from collections import Counter

LIMITS = {"proc": 20, "desc": 25, "item": 25, "cell": 25, "caption": 25, "alt": 25, "head": 12}
MAX_SENTENCES = 6

CONTRACTION = re.compile(
    r"\b\w+n't\b|\b(?:it|that|there|here|what|let|who|he|she|they|we|you|I)['’](?:s|re|ve|ll|d|m)\b|\b\w+['’](?:re|ve|ll|m)\b", re.I)
LATIN = re.compile(r"\b(?:e\.g\.|i\.e\.|etc\b\.?|vs\.?|cf\.|et al\.?|viz\.|n\.b\.)", re.I)
MODALS = re.compile(r"\b(?:should|could|would|might|may)\b", re.I)
SEMICOLON = re.compile(r";")
BANNED_TERMS = [
    (re.compile(r"\bvariables?\b", re.I), "feature"),
    (re.compile(r"\bpredictors?\b", re.I), "feature"),
    (re.compile(r"\bengineered columns?\b", re.I), "feature"),
    (re.compile(r"\bwork-?flow\b", re.I), "pipeline"),
    (re.compile(r"\bground truth\b", re.I), "truth"),
    (re.compile(r"\bleakage regime\b", re.I), "regime"),
]

# Allowed digit patterns in templates (names, dates, units that are part of a name).
ALLOWED_DIGITS = [
    r"ASD-STE100", r"\btop-\d+\b", r"MS2\w*", r"(?<![\d.])0\.5(?![\d])", r"\bF[1-5]\b", r"MRR@25", r"\b\d{4}-\d{2}-\d{2}\b", r"CASMI 2026", r"Enveda-180", r"\benveda-180\b",
    r"NIST20", r"CC BY(?:-NC)?(?:-ND)? \d\.\d", r"Apache-2\.0", r"BSD-3-Clause", r"\bLGPL 2\.1\b", r"\bv4n\b", r"\bP100\b",
    r"\bMS2\b", r"\bMS1\b", r"\bMS/MS\b", r"\bLC-MS/MS\b", r"\bCO2\b", r"\bH2O\b", r"\bNH3\b", r"\bNH4\b", r"\bM\+H\b",
    r"\bm/z\b", r"\bM\+[12]\b", r"\b[Cc]lass[ -][123]\b", r"SHA-256", r"\bMIST-CF\b", r"\bGLACIER\b", r"\bICEBERG\b", r"\bRTX 5070 Ti\b", r"\bUltra 9 275HX\b", r"\bQ[123]\b",
    r"\bmetric key 14\b", r"\b1/K0\b", r"\bCCS\b", r"\bUnicode\b", r"\bMassSpecGym\b", r"\bSIRIUS 6\b",
]
_ALLOWED = re.compile("|".join(ALLOWED_DIGITS))

NON_STE_WORDS = re.compile(
    r"\b(?:ensure[sd]?|perform(?:s|ed)?|utili[sz](?:e|es|ed)|however|therefore|thus|hence|additionally|furthermore|moreover|whereas|"
    r"whilst|prior to|in order to|subsequently|obtain(?:s|ed)?|indicates?|demonstrates?|attempts?|assists?|numerous|various|"
    r"significantly|substantially|approximately|relatively|essentially|basically|simply|just|very|quite|rather|also|only)\b", re.I)
GERUND_OK = {"during", "nothing", "anything", "something", "everything", "string", "ring", "thing", "bring", "king", "spring",
             "sing", "wing", "ping", "being", "morning", "evening", "building", "ceiling", "pudding", "sibling", "darling",
             "training", "matching", "ranking", "scoring", "pooling", "sampling", "scaling", "binning", "testing", "tuning",
             "cleaning", "boosting", "building", "processing", "mapping", "weighting", "counting", "setting", "settings",
             "fingerprinting", "lipid", "following", "missing", "existing", "remaining", "increasing", "nothing"}
PASSIVE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+(?:\w+ly\s+)?(?:\w+ed|made|done|shown|given|found|seen|set|kept|put|run|built|written|read|"
    r"taken|known|chosen|hidden|left|lost|held|drawn|began|begun|spun|sent|told|understood|worn|won|bought|brought|caught|taught|thought)\b",
    re.I)
PASSIVE_OK = re.compile(r"\b(?:is|are|was|were|be|been)\s+(?:ed|need|speed|seed|feed|embed|fixed width)\b", re.I)

FUNCTION_WORDS = set("""a an the of to in on at by for from with without into onto over under between among through about against as
and or but nor so if when while than that this these those it its they them their he she his her we our you your i is are was were be been being
am do does did done have has had can will must not no yes all any each every some one two three four five six per more most less least
very also only just still then there here where which who whom whose what how why both either neither other another same such own""".split())


def strip_markup(t: str) -> str:
    t = re.sub(r"`[^`]*`", "CODE", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    t = t.replace("**", "").replace("*", "")
    return t


def sentences(t: str) -> list[str]:
    t = strip_markup(t).strip()
    if not t:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"(\[])", t)
    return [p.strip() for p in parts if p.strip()]


def n_words(s: str) -> int:
    return sum(1 for tok in s.split() if re.search(r"[A-Za-z0-9]", tok))


def digits_outside_allowed(raw: str) -> list[str]:
    t = re.sub(r"`[^`]*`", " ", raw)
    t = re.sub(r"\]\([^)]*\)", "]", t)
    t = re.sub(r"\{[^{}]*\}", " ", t)
    t = _ALLOWED.sub(" ", t)
    return re.findall(r"\S*\d\S*", t)


class STEChecker:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, kind: str, raw: str, expanded: str, where: str = ""):
        self.items.append({"kind": kind, "raw": raw, "text": expanded, "where": where})

    # ------------------------------------------------------------------
    def run(self, exclude_where: tuple[str, ...] = ()) -> dict:
        hard: list[str] = []
        review = {"passive": [], "gerund": Counter(), "word": Counter(), "cluster": [], "paren": 0, "possessive": []}
        n_sent = n_words_total = 0
        longest: dict[str, tuple[int, str]] = {}
        lengths: dict[str, list[int]] = {}
        n_items = 0
        for it in self.items:
            kind, raw, text, where = it["kind"], it["raw"], it["text"], it["where"]
            counted = where not in exclude_where
            if kind not in LIMITS:
                continue
            n_items += int(counted)
            # digits typed in a template
            if kind != "head" or True:
                bad = digits_outside_allowed(raw)
                if bad:
                    hard.append(f"[{where}] number typed in text (use a fact): {bad[:4]} in: {raw[:90]!r}")
            plain = strip_markup(text)
            for rx, label in ((CONTRACTION, "contraction"), (LATIN, "Latin abbreviation"), (MODALS, "modal verb"),
                              (SEMICOLON, "semicolon")):
                m = rx.search(plain)
                if m:
                    hard.append(f"[{where}] {label} '{m.group(0)}' in: {plain[:90]!r}")
            for rx, pref in BANNED_TERMS:
                m = rx.search(plain)
                if m:
                    hard.append(f"[{where}] term '{m.group(0)}': use '{pref}' in: {plain[:90]!r}")
            sents = sentences(text)
            lim = LIMITS[kind]
            if kind == "desc" and len(sents) > MAX_SENTENCES:
                hard.append(f"[{where}] paragraph has {len(sents)} sentences (limit {MAX_SENTENCES}): {plain[:90]!r}")
            for s in sents:
                w = n_words(s)
                if counted:
                    n_sent += 1
                    n_words_total += w
                    lengths.setdefault(kind, []).append(w)
                    if w > longest.get(kind, (0, ""))[0]:
                        longest[kind] = (w, s)
                if w > lim:
                    hard.append(f"[{where}] {w} words in a {kind} sentence (limit {lim}): {s[:110]!r}")
            # review lists
            for m in PASSIVE.finditer(plain):
                if not PASSIVE_OK.match(m.group(0)):
                    review["passive"].append((where, m.group(0), plain[max(0, m.start() - 30): m.end() + 30]))
            for g in re.findall(r"\b[a-z]{3,}ing\b", plain):
                if g not in GERUND_OK:
                    review["gerund"][g] += 1
            for m in NON_STE_WORDS.finditer(plain):
                review["word"][m.group(0).lower()] += 1
            review["paren"] += plain.count("(")
            words = re.findall(r"[A-Za-z][A-Za-z-]*", plain)
            run = []
            for wd in words + ["."]:
                if wd.islower() and wd not in FUNCTION_WORDS and not wd.endswith("ly"):
                    run.append(wd)
                else:
                    if len(run) >= 4:
                        review["cluster"].append((where, " ".join(run)))
                    run = []
            for m in re.finditer(r"\b[A-Za-z]+['’]s\b", plain):
                review["possessive"].append((where, m.group(0)))
        mean = {k: round(sum(v) / len(v), 1) for k, v in lengths.items() if v}
        return {"hard": hard, "review": review, "n_items": n_items, "n_sentences": n_sent, "n_words": n_words_total,
                "longest": {k: v for k, v in longest.items()}, "mean": mean,
                "mean_all": round(n_words_total / n_sent, 1) if n_sent else 0.0}

    @staticmethod
    def print_summary(res: dict, limit: int = 12):
        print("\nSTE style check (mechanical; not the official dictionary)")
        print(f"  checked {res['n_items']} text items, {res['n_sentences']} sentences, {res['n_words']} words; "
              f"mean sentence length {res['mean_all']} words")
        for k, (w, s) in sorted(res["longest"].items()):
            print(f"  longest {k} sentence: {w} words ({'limit ' + str(LIMITS[k])}): {s[:90]!r}")
        print(f"  hard violations: {len(res['hard'])}")
        for h in res["hard"][:60]:
            print("   ", h)
        r = res["review"]
        print(f"  review: passive patterns {len(r['passive'])}, -ing words {sum(r['gerund'].values())} "
              f"({len(r['gerund'])} different), unapproved-word hits {sum(r['word'].values())}, possible noun clusters {len(r['cluster'])}, "
              f"parentheses {r['paren']}, possessives {len(r['possessive'])}")
        if r["passive"]:
            print("  passive (first %d):" % limit)
            for w, m, ctx in r["passive"][:limit]:
                print(f"    [{w}] ...{ctx}...")
        if r["gerund"]:
            print("  -ing words:", ", ".join(f"{g} x{c}" for g, c in r["gerund"].most_common(30)))
        if r["word"]:
            print("  words to review:", ", ".join(f"{g} x{c}" for g, c in r["word"].most_common(20)))
        if r["cluster"]:
            print("  possible noun clusters (first %d):" % limit)
            for w, c in r["cluster"][:limit]:
                print(f"    [{w}] {c}")

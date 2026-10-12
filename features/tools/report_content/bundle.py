"""The object that every part of the report receives: inputs, parsed data and the fact registry."""
from __future__ import annotations

import re

from .data import Data
from .sources import Facts, Inputs


class Bundle:
    def __init__(self, inp: Inputs, data: Data, facts: Facts):
        self.inp, self.d, self.F = inp, data, facts

    def fact(self, name: str, value, origin: str):
        return self.F.add(name, value, origin)

    def grab(self, name: str, key: str, pattern: str, group: int | str = 1, cast=str, flags: int = re.S):
        """Register a fact taken out of a source document with a regular expression."""
        raw = self.inp.grab(key, pattern, group, flags)
        if cast in (int, float):
            val = cast(raw.replace(",", "").replace("+", "").strip())
        else:
            val = raw.strip()
        return self.F.add(name, val, f"{self.inp[key].rel}: /{pattern[:70]}/")

    def tablecell(self, name: str, key: str, header_starts: tuple[str, ...], row_match: dict, column: str, cast=str):
        """Register a fact taken from one cell of a Markdown table in a source document."""
        from .data import find_table, table_rows
        from .mdhtml import plain
        rows = table_rows(find_table(self.inp.text(key), *header_starts))
        for r in rows:
            if all(plain(r.get(k, "")) == v for k, v in row_match.items()):
                raw = plain(r[column]).replace(",", "").replace("+", "").strip()
                val = cast(raw) if cast in (int, float) else raw
                return self.F.add(name, val, f"{self.inp[key].rel}: table '{header_starts[0]}...', row {row_match}, column '{column}'")
        raise LookupError(f"row {row_match} not found in table {header_starts} of {key}")

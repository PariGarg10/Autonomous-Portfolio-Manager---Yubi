"""Append-only, hash-chained audit ledger.

Each entry stores sha256(prev_hash || canonical_json(entry)). Altering, dropping
or reordering any entry breaks every hash after it, which ``verify`` detects.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)


def _default(o: Any):
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "value"):
        return o.value
    raise TypeError(f"not serialisable: {type(o)}")


class AuditLedger:
    def __init__(self) -> None:
        self.entries: list[dict] = []
        self.head = GENESIS
        self.counts: dict[str, int] = {}

    def append(self, day: int, kind: str, client: str | None = None, **payload: Any) -> str:
        body = {"seq": len(self.entries), "day": day, "kind": kind, "client": client, "data": payload}
        body_json = _canonical(body)
        h = hashlib.sha256((self.head + body_json).encode()).hexdigest()
        entry = json.loads(body_json)
        entry["prev"] = self.head
        entry["hash"] = h
        self.entries.append(entry)
        self.head = h
        self.counts[kind] = self.counts.get(kind, 0) + 1
        return h

    def write(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for e in self.entries:
                fh.write(_canonical(e) + "\n")


def verify(entries: Iterable[dict]) -> bool:
    prev = GENESIS
    for i, e in enumerate(entries):
        body = {k: e[k] for k in ("seq", "day", "kind", "client", "data")}
        if e["seq"] != i or e["prev"] != prev:
            return False
        h = hashlib.sha256((prev + _canonical(body)).encode()).hexdigest()
        if h != e["hash"]:
            return False
        prev = h
    return True


def read(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]

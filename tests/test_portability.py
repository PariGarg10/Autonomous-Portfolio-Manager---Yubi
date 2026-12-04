"""Every text file is read and written as UTF-8, whatever the OS default (Windows uses cp1252)."""

import re
from pathlib import Path

CALL = re.compile(r"(\.write_text\(|\.read_text\(|(?<![\w.])open\()")


def _calls_without_encoding(src: str):
    for m in CALL.finditer(src):
        depth, j = 1, m.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(src[j], 0)
            j += 1
        args = src[m.end(): j - 1]
        if "encoding=" not in args and '"rb"' not in args and '"wb"' not in args:
            yield src.count("\n", 0, m.start()) + 1


def test_text_io_always_names_utf8():
    root = Path(__file__).resolve().parents[1]
    bad = [f"{p.relative_to(root)}:{line}" for d in ("src", "tests") for p in sorted((root / d).rglob("*.py"))
           for line in _calls_without_encoding(p.read_text(encoding="utf-8"))]
    assert not bad, f"text I/O without encoding='utf-8': {bad}"

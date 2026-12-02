"""Measures how consistent the "Source:" line is in the answers of the last evaluation.

Expected format (last line of the answer):
  Source: BigQuery (table1, table2)
  Source: Policy (file.md, section)
  Source: BigQuery (table1) | Policy (file.md, section)

Usage (from the project root):  python scripts/check_source.py
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PART = re.compile(r"^(BigQuery|Policy) \([^()]+\)$")


def source_ok(answer: str) -> bool:
    lines = [line.strip() for line in answer.strip().splitlines() if line.strip()]
    if not lines or not lines[-1].startswith("Source: "):
        return False
    parts = lines[-1].removeprefix("Source: ").rstrip(".").split(" | ")
    return all(PART.match(p.strip().strip("*`")) for p in parts)


cases = json.loads((ROOT / "eval" / "results.json").read_text(encoding="utf-8"))["cases"]
cases = [c for c in cases if c["tools_used"]]  # out-of-scope questions have no source
ok = 0
for c in cases:
    good = source_ok(c["answer"])
    ok += good
    last = c["answer"].strip().splitlines()[-1] if c["answer"].strip() else ""
    print(f"{'OK  ' if good else 'FAIL'} {c['id']:<16} {last[:90]}")
print(f"\nSource consistency: {ok}/{len(cases)} = {ok / len(cases):.0%}")

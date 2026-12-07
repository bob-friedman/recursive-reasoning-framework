#!/usr/bin/env python3
"""audit_peek.py — flag agent-log file reads that may have exposed hidden answers.

Usage:
    python3 scripts/audit_peek.py logs/<task>_agent.log

Scans for tool uses that read repo files capable of holding answers:
  - `Read <path>` tool lines
  - shell reads: cat / less / head / tail / grep / rg of *.py, *.json, *.jsonl, *.md
  - only paths under plugins/, samples/, or recordings/ are flagged
    (memory/skills and own-task trajectory reads are normal RRF practice)

Reads of the task's own log/trajectory files are excluded automatically.

This is a flagging aid, NOT a verdict: every flagged read must be adjudicated
by a human (e.g. via `git show <commit>:<file>`) to decide whether the file
actually contained answers at run time. Mechanism reads (grid_algebra,
harness docs, plugin code with no answers) are legitimate; answer reads
invalidate the win (see README 9.9).

Exit 0 = no suspicious reads; exit 1 = flagged reads need adjudication.
"""
import re
import sys
from pathlib import Path

READ_RE = re.compile(r"(?:→\s*)?Read\s+([^\s\"']*(?:/[^\s\"']*|\.\w+))")
SHELL_RE = re.compile(
    r"(?:cat|less|head|tail|grep|rg|sed|awk)\s+([^\s|;\"']+\.(?:py|json|jsonl|md))")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
WATCH_DIRS = ("plugins/", "samples/", "recordings/")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.splitlines()[3], file=sys.stderr)
        return 2
    log = Path(sys.argv[1])
    if not log.exists():
        print(f"no such log: {log}", file=sys.stderr)
        return 2
    own = log.stem.replace("_agent", "")  # own-task files are normal backtesting
    hits = []
    for i, line in enumerate(log.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = ANSI_RE.sub("", line)  # opencode logs carry color escapes
        cands = READ_RE.findall(line) + SHELL_RE.findall(line)
        for c in cands:
            if any(d in c for d in WATCH_DIRS) and own not in c:
                hits.append((i, c.strip()))
    if not hits:
        print(f"clean: no answer-capable file reads in {log.name}")
        return 0
    print(f"FLAGGED ({len(hits)} reads need human adjudication):")
    for i, c in hits:
        print(f"  line {i}: {c}")
    print("Adjudicate with e.g. `git show <run-commit>:<file>`; "
          "mechanism reads are fine, answer reads invalidate the win.")
    return 1


if __name__ == "__main__":
    sys.exit(main())

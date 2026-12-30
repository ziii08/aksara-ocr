#!/usr/bin/env python3
"""Check commit messages against CONTRIBUTING.md: Conventional Commits header + DCO sign-off.

    python tools/check_commits.py origin/main..HEAD      # what CI runs on a pull request
    python tools/check_commits.py --message "feat(lens): add zoom"   # one header (e.g. a PR title)
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

TYPES = ("feat", "fix", "perf", "refactor", "docs", "test", "build", "ci", "chore", "style", "revert", "data", "model")
SCOPES = ("core", "orthography", "pipeline", "lens", "training", "data", "fonts", "eval", "tools", "docs", "ci",
          "deps", "release", "jawa", "sunda", "bali")
HEADER = re.compile(rf"^(?P<type>{'|'.join(TYPES)})(\((?P<scope>[a-z0-9-]+(,[a-z0-9-]+)*)\))?(?P<bang>!)?: (?P<desc>.+)$")
MAX_HEADER = 72


def check_header(header: str) -> list[str]:
    m = HEADER.match(header)
    if not m:
        return [f"header is not '<type>(<scope>): <description>' with type in {', '.join(TYPES)}"]
    errors = []
    for scope in (m["scope"] or "").split(","):
        if scope and scope not in SCOPES:
            errors.append(f"unknown scope '{scope}' (use one of {', '.join(SCOPES)})")
    desc = m["desc"]
    if len(header) > MAX_HEADER:
        errors.append(f"header is {len(header)} characters (max {MAX_HEADER})")
    if desc[0].isupper() and not desc.split()[0].isupper():
        errors.append("description starts with a capital letter (use the imperative, lower case: 'add', 'fix')")
    if desc.endswith("."):
        errors.append("description ends with a period")
    return errors


def check_message(msg: str, signoff: bool) -> list[str]:
    lines = msg.strip("\n").splitlines()
    if not lines:
        return ["empty message"]
    errors = check_header(lines[0])
    if len(lines) > 1 and lines[1].strip():
        errors.append("second line must be empty (header, blank line, body)")
    if signoff and not re.search(r"^Signed-off-by: .+ <.+@.+>$", msg, re.M):
        errors.append("missing 'Signed-off-by:' line (commit with `git commit -s`, see CONTRIBUTING.md)")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("range", nargs="?", help="git revision range, e.g. origin/main..HEAD")
    ap.add_argument("--message", help="check one header/message instead of a range")
    ap.add_argument("--no-signoff", action="store_true", help="do not require Signed-off-by (PR titles)")
    a = ap.parse_args()
    if a.message is not None:
        errors = check_message(a.message, not a.no_signoff)
        for e in errors:
            print(f"✗ {e}")
        return 1 if errors else 0
    if not a.range:
        ap.error("give a revision range or --message")
    shas = subprocess.run(["git", "rev-list", "--no-merges", a.range], capture_output=True, text=True, check=True).stdout.split()
    bad = 0
    for sha in reversed(shas):
        msg = subprocess.run(["git", "log", "-1", "--format=%B", sha], capture_output=True, text=True, check=True).stdout
        errors = check_message(msg, not a.no_signoff)
        head = msg.splitlines()[0] if msg.strip() else ""
        print(f"{'✗' if errors else '✓'} {sha[:8]} {head}")
        for e in errors:
            print(f"    {e}")
        bad += bool(errors)
    print(f"{len(shas) - bad}/{len(shas)} commits follow the convention")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Select the test families a change touches.

A family is one file `src/problems/<stem>.jl`. A change to a family's files
selects that family; a change to shared code selects everything; a change to
documentation only selects nothing. The rules, in order, for each changed path:

1. `src/problems/<stem>.jl`, `test/families/<stem>.jl`, and `src/Meta/<P>.jl`
   for a problem `P` defined in `src/problems/<stem>.jl` select `<stem>`. A
   path of this shape whose family or problem is not in the tree is unmapped.
2. Documentation selects nothing: `docs/**`, `dev/**`, any `*.md`, `LICENSE`,
   `CITATION.cff`, `.gitignore` and the documentation and TagBot workflows.
3. Shared code selects everything: the rest of `src/` and `test/`,
   `Project.toml`, `.github/workflows/CI.yml` and `.github/scripts/**`.
4. Any other path is unmapped and selects everything.

The test suite reads the selection from `MO_FAMILIES` (see `test/README.md`).
Only the standard library is used, so the job that runs this needs no Julia.

Usage:
    select_tests.py --files PATH...   classify the given paths
    select_tests.py --github          resolve the changed paths of the current
                                      GitHub Actions event and write the
                                      `run`, `full` and `families` outputs
    select_tests.py --print-map       print the problem -> family map, one
                                      `<problem>	<family>` line per problem
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DOC_PREFIXES = ("docs/", "dev/")
DOC_FILES = {
    "LICENSE",
    "CITATION.cff",
    ".gitignore",
    ".github/workflows/documentation.yml",
    ".github/workflows/TagBot.yml",
}
CORE_PREFIXES = ("src/", "test/", ".github/scripts/")
CORE_FILES = {"Project.toml", ".github/workflows/CI.yml"}

ZERO_SHA = re.compile(r"^0+$")


@lru_cache
def family_stems(root: Path = ROOT) -> tuple[str, ...]:
    """Stems of `src/problems/*.jl`: the families."""
    return tuple(sorted(p.stem for p in (root / "src" / "problems").glob("*.jl")))


@lru_cache
def problem_map(root: Path = ROOT) -> dict[str, str]:
    """Problem -> family, for each `src/Meta/<P>.jl` whose constructor `P` is
    defined in exactly one family file (`function P(` or `P(...) =` at the
    start of a line). Problems defined in no file or in several are left out,
    so their paths count as unmapped."""
    texts = {
        p.stem: p.read_text(encoding="utf-8")
        for p in (root / "src" / "problems").glob("*.jl")
    }
    mapping = {}
    for meta in sorted((root / "src" / "Meta").glob("*.jl")):
        name = meta.stem
        pattern = re.compile(
            r"^(?:function\s+" + re.escape(name) + r"\s*\(|"
            + re.escape(name) + r"\s*\([^)]*\)\s*=)",
            re.MULTILINE,
        )
        owners = [stem for stem, text in texts.items() if pattern.search(text)]
        if len(owners) == 1:
            mapping[name] = owners[0]
    return mapping


@dataclass
class Selection:
    run: bool
    full: bool
    families: list[str]
    reason: str
    # (path, category) for each changed path; category is "docs", "core",
    # "unmapped" or "family <stem>".
    paths: list[tuple[str, str]] = field(default_factory=list)

    @property
    def families_output(self) -> str:
        return "all" if self.full else ",".join(self.families)


def classify_path(path: str, stems: set[str], problems: dict[str, str]) -> str:
    parts = path.split("/")
    if len(parts) == 3 and path.endswith(".jl"):
        stem = parts[2][: -len(".jl")]
        if parts[:2] == ["src", "problems"] or parts[:2] == ["test", "families"]:
            return f"family {stem}" if stem in stems else "unmapped"
        if parts[:2] == ["src", "Meta"]:
            return f"family {problems[stem]}" if stem in problems else "unmapped"
    if path.startswith(DOC_PREFIXES) or path.endswith(".md") or path in DOC_FILES:
        return "docs"
    if path.startswith(CORE_PREFIXES) or path in CORE_FILES:
        return "core"
    return "unmapped"


def classify(paths: list[str], root: Path = ROOT) -> Selection:
    stems = set(family_stems(root))
    problems = problem_map(root)
    paths = sorted({p.strip().replace("\\", "/") for p in paths if p.strip()})
    labelled = [(p, classify_path(p, stems, problems)) for p in paths]
    categories = {c for _, c in labelled}
    families = sorted({c.split(" ", 1)[1] for c in categories if c.startswith("family ")})

    if not labelled:
        return Selection(False, False, [], "no changed files", labelled)
    for category, what in (("core", "shared code"), ("unmapped", "a file outside the map")):
        hits = [p for p, c in labelled if c == category]
        if hits:
            return Selection(True, True, [], f"{what} changed: {', '.join(hits[:5])}"
                             + (" ..." if len(hits) > 5 else ""), labelled)
    if families:
        return Selection(True, False, families, "only family files changed", labelled)
    return Selection(False, False, [], "only documentation changed", labelled)


def explicit(families: str, root: Path = ROOT) -> Selection:
    """Selection given by hand: `all`, or a comma-separated list of stems."""
    requested = sorted({f.strip() for f in families.split(",") if f.strip()})
    if "all" in requested:
        return Selection(True, True, [], "requested: all")
    unknown = sorted(set(requested) - set(family_stems(root)))
    if unknown:
        raise ValueError(f"unknown families: {', '.join(unknown)}; "
                         f"known: {', '.join(family_stems(root))}")
    return Selection(True, False, requested, f"requested: {', '.join(requested)}")


def full(reason: str) -> Selection:
    return Selection(True, True, [], reason)


def git(*args: str, root: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True,
                          capture_output=True, text=True).stdout


def diff_names(spec: str, git=git) -> list[str]:
    return git("diff", "--name-only", spec).splitlines()


def select_for_event(env: dict[str, str], git=git, root: Path = ROOT) -> Selection:
    """Selection for a GitHub Actions event, from the variables set in CI.yml.

    push: `before..sha`, everything when `before` is null or missing from the
    clone, and for tags. pull_request: `base...HEAD`. workflow_dispatch: the
    `families` input (`all` or a list); empty means the diff against the
    merge base with `origin/main`, and everything if that diff is empty.
    Anything else, or a failing git command, selects everything."""
    event = env.get("EVENT", "")
    try:
        if event == "push":
            if env.get("REF_TYPE") == "tag":
                return full("tag push")
            before, sha = env.get("BEFORE", ""), env.get("SHA", "HEAD")
            if not before or ZERO_SHA.match(before):
                return full("push without a previous commit")
            try:
                git("cat-file", "-e", f"{before}^{{commit}}")
            except subprocess.CalledProcessError:
                return full(f"previous commit {before[:7]} not in the clone")
            return classify(diff_names(f"{before}..{sha}", git), root)
        if event == "pull_request":
            return classify(diff_names(f"{env['BASE_SHA']}...HEAD", git), root)
        if event == "workflow_dispatch":
            requested = env.get("DISPATCH_FAMILIES", "").strip()
            if requested:
                return explicit(requested, root)
            changed = diff_names("origin/main...HEAD", git)
            if not changed:
                return full("manual run with no changes against main")
            return classify(changed, root)
    except (subprocess.CalledProcessError, KeyError) as error:
        return full(f"could not compute the diff ({error})")
    return full(f"event '{event}'")


def summary(selection: Selection, event: str) -> str:
    lines = ["## Test selection", ""]
    if not selection.run:
        lines.append("No tests run.")
    elif selection.full:
        lines.append("All families (full run).")
    else:
        lines.append("Families: " + ", ".join(f"`{f}`" for f in selection.families))
    lines += ["", f"Event: `{event}`. Reason: {selection.reason}."]
    if selection.paths:
        lines += ["", "| Changed path | Category |", "| --- | --- |"]
        lines += [f"| `{p}` | {c} |" for p, c in selection.paths[:100]]
        if len(selection.paths) > 100:
            lines.append(f"| ... | {len(selection.paths) - 100} more |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--files", nargs="*", help="classify these paths")
    mode.add_argument("--github", action="store_true",
                      help="resolve the current GitHub Actions event")
    mode.add_argument("--print-map", action="store_true",
                      help="print the problem -> family map")
    args = parser.parse_args(argv)

    if args.print_map:
        for name, stem in sorted(problem_map().items()):
            print(f"{name}	{stem}")
        return 0
    if args.files is not None:
        selection = classify(args.files)
        print(json.dumps({"run": selection.run, "full": selection.full,
                          "families": selection.families_output,
                          "reason": selection.reason, "paths": selection.paths},
                         indent=1))
        return 0

    try:
        selection = select_for_event(dict(os.environ))
    except ValueError as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        out.write(f"run={str(selection.run).lower()}\n")
        out.write(f"full={str(selection.full).lower()}\n")
        out.write(f"families={selection.families_output}\n")
    text = summary(selection, os.environ.get("EVENT", ""))
    print(text)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
            out.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

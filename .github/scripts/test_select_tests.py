#!/usr/bin/env python3
"""Tests of select_tests.py against the repository tree.

Run with `python .github/scripts/test_select_tests.py` (no dependencies)."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import select_tests as st  # noqa: E402


def selected(paths):
    s = st.classify(paths)
    return s.run, s.full, s.families


class Map(unittest.TestCase):
    def test_every_meta_file_has_one_family(self):
        metas = sorted(p.stem for p in (st.ROOT / "src" / "Meta").glob("*.jl"))
        self.assertEqual(sorted(st.problem_map()), metas)

    def test_families_are_the_problem_files(self):
        stems = st.family_stems()
        self.assertEqual(set(st.problem_map().values()), set(stems))
        self.assertIn("mgh1981", stems)

    def test_names_that_differ_from_the_stem(self):
        m = st.problem_map()
        self.assertEqual(m["MOP2"], "vv1999")
        self.assertEqual(m["Toi10"], "toi1983")
        self.assertEqual(m["LTDZ1"], "ltdz2002")
        self.assertEqual(m["Far1"], "far2002")
        self.assertEqual(m["FA1"], "fa2002")


class Classify(unittest.TestCase):
    def test_one_family(self):
        self.assertEqual(selected(["src/problems/zdt2000.jl"]), (True, False, ["zdt2000"]))

    def test_two_families(self):
        self.assertEqual(
            selected(["src/problems/zdt2000.jl", "src/problems/mgh1981.jl"]),
            (True, False, ["mgh1981", "zdt2000"]),
        )

    def test_family_test_file_only(self):
        self.assertEqual(selected(["test/families/zdt2000.jl"]), (True, False, ["zdt2000"]))

    def test_meta_file_only(self):
        self.assertEqual(selected(["src/Meta/ZDT1.jl"]), (True, False, ["zdt2000"]))
        self.assertEqual(selected(["src/Meta/MOP2.jl"]), (True, False, ["vv1999"]))

    def test_family_with_documentation(self):
        self.assertEqual(
            selected(["src/problems/mgh1981.jl", "docs/src/problems/mgh.md",
                      "CHANGELOG.md", "dev/hessian-battery/families/MGH.jl"]),
            (True, False, ["mgh1981"]),
        )

    def test_core_selects_everything(self):
        for path in ("src/types.jl", "src/evaluation.jl", "src/MultiObjectiveProblems.jl",
                     "test/TestUtils.jl", "test/runtests.jl",
                     "test/hessians/H_analytic_vs_fd.jl", "test/Project.toml",
                     "Project.toml", ".github/workflows/CI.yml",
                     ".github/scripts/select_tests.py",
                     ".github/scripts/test_select_tests.py"):
            with self.subTest(path=path):
                self.assertEqual(selected([path]), (True, True, []))
                self.assertEqual(st.classify([path]).families_output, "all")

    def test_core_with_a_family(self):
        self.assertEqual(selected(["src/problems/zdt2000.jl", "src/types.jl"]),
                         (True, True, []))

    def test_documentation_only(self):
        for paths in (["docs/src/index.md"], ["docs/make.jl", "docs/Project.toml"],
                      ["CHANGELOG.md"], ["README.md", "test/README.md"],
                      ["dev/hessian-battery/run.jl"], ["LICENSE"], ["CITATION.cff"],
                      [".gitignore"], [".github/workflows/documentation.yml"],
                      [".github/workflows/TagBot.yml"]):
            with self.subTest(paths=paths):
                self.assertEqual(selected(paths), (False, False, []))

    def test_outside_the_map_selects_everything(self):
        for path in ("codecov.yml", ".github/dependabot.yml", "src/Meta/NOPE.jl",
                     "src/problems/nope2026.jl", "test/families/nope2026.jl",
                     "Makefile"):
            with self.subTest(path=path):
                self.assertEqual(selected([path]), (True, True, []))

    def test_empty_list(self):
        self.assertEqual(selected([]), (False, False, []))
        self.assertEqual(selected(["", "  "]), (False, False, []))

    def test_windows_separators(self):
        self.assertEqual(selected(["src\\problems\\zdt2000.jl"]), (True, False, ["zdt2000"]))


class FakeGit:
    """Records git calls and answers `diff` with a fixed list."""

    def __init__(self, changed=(), missing=()):
        self.changed, self.missing, self.calls = list(changed), set(missing), []

    def __call__(self, *args):
        self.calls.append(args)
        if args[0] == "cat-file":
            if args[2].split("^")[0] in self.missing:
                raise subprocess.CalledProcessError(1, ["git", *args])
            return ""
        if args[0] == "diff":
            return "\n".join(self.changed)
        raise AssertionError(args)


class Events(unittest.TestCase):
    def select(self, env, git):
        s = st.select_for_event(env, git)
        return s.run, s.full, s.families

    def test_push_uses_before_and_sha(self):
        git = FakeGit(["src/problems/mgh1981.jl"])
        env = {"EVENT": "push", "REF_TYPE": "branch", "BEFORE": "a" * 40, "SHA": "b" * 40}
        self.assertEqual(self.select(env, git), (True, False, ["mgh1981"]))
        self.assertIn(("diff", "--name-only", "a" * 40 + ".." + "b" * 40), git.calls)

    def test_push_documentation_only(self):
        git = FakeGit(["CHANGELOG.md"])
        env = {"EVENT": "push", "REF_TYPE": "branch", "BEFORE": "a" * 40, "SHA": "b" * 40}
        self.assertEqual(self.select(env, git), (False, False, []))

    def test_push_without_previous_commit(self):
        for before in ("0" * 40, ""):
            env = {"EVENT": "push", "REF_TYPE": "branch", "BEFORE": before, "SHA": "b" * 40}
            self.assertEqual(self.select(env, FakeGit(["CHANGELOG.md"])), (True, True, []))

    def test_push_previous_commit_not_in_clone(self):
        env = {"EVENT": "push", "REF_TYPE": "branch", "BEFORE": "a" * 40, "SHA": "b" * 40}
        git = FakeGit(["CHANGELOG.md"], missing={"a" * 40})
        self.assertEqual(self.select(env, git), (True, True, []))

    def test_tag(self):
        env = {"EVENT": "push", "REF_TYPE": "tag", "BEFORE": "0" * 40, "SHA": "b" * 40}
        self.assertEqual(self.select(env, FakeGit(["CHANGELOG.md"])), (True, True, []))

    def test_pull_request(self):
        git = FakeGit(["test/families/zdt2000.jl"])
        env = {"EVENT": "pull_request", "BASE_SHA": "c" * 40}
        self.assertEqual(self.select(env, git), (True, False, ["zdt2000"]))
        self.assertIn(("diff", "--name-only", "c" * 40 + "...HEAD"), git.calls)

    def test_dispatch_all(self):
        env = {"EVENT": "workflow_dispatch", "DISPATCH_FAMILIES": " all "}
        self.assertEqual(self.select(env, FakeGit()), (True, True, []))

    def test_dispatch_list(self):
        env = {"EVENT": "workflow_dispatch", "DISPATCH_FAMILIES": "zdt2000, mgh1981"}
        self.assertEqual(self.select(env, FakeGit()), (True, False, ["mgh1981", "zdt2000"]))

    def test_dispatch_unknown_family_is_an_error(self):
        env = {"EVENT": "workflow_dispatch", "DISPATCH_FAMILIES": "mgh1981,zdt"}
        with self.assertRaises(ValueError):
            st.select_for_event(env, FakeGit())

    def test_dispatch_empty_uses_the_merge_base_with_main(self):
        git = FakeGit(["src/Meta/MGH9.jl"])
        env = {"EVENT": "workflow_dispatch", "DISPATCH_FAMILIES": ""}
        self.assertEqual(self.select(env, git), (True, False, ["mgh1981"]))
        self.assertIn(("diff", "--name-only", "origin/main...HEAD"), git.calls)

    def test_dispatch_empty_without_changes(self):
        env = {"EVENT": "workflow_dispatch", "DISPATCH_FAMILIES": ""}
        self.assertEqual(self.select(env, FakeGit([])), (True, True, []))

    def test_other_event(self):
        self.assertEqual(self.select({"EVENT": "schedule"}, FakeGit()), (True, True, []))


if __name__ == "__main__":
    unittest.main(verbosity=2)

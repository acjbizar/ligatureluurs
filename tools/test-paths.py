#!/usr/bin/env python3
"""Check repository-root path resolution independently of the caller's cwd."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from project_paths import REPO_ROOT, repo_path


class ProjectPathsTest(unittest.TestCase):
    def test_relative_paths(self):
        for value in ("sketches", "dist/fonts", "build/vf", "data/manifest.json"):
            self.assertEqual(repo_path(value), (REPO_ROOT / value).resolve())

    def test_absolute_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "output"
            self.assertEqual(repo_path(path), path.resolve())

    def test_different_working_directories(self):
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from project_paths import repo_path; "
            "print(repo_path('sketches')); print(repo_path('dist/fonts'))"
        )
        with tempfile.TemporaryDirectory() as tmp:
            expected = [str(REPO_ROOT / "sketches"), str(REPO_ROOT / "dist/fonts")]
            for cwd in (REPO_ROOT, REPO_ROOT / "tools", Path(tmp)):
                with self.subTest(cwd=cwd):
                    result = subprocess.run(
                        [sys.executable, "-c", code, str(REPO_ROOT / "tools")],
                        cwd=cwd, check=True, capture_output=True, text=True,
                    )
                    self.assertEqual(result.stdout.splitlines(), expected)


if __name__ == "__main__":
    unittest.main()

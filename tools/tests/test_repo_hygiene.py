"""Repository path and execution hygiene regression tests (`M4` / `ADR-0032`)."""

from __future__ import annotations

import ast
import pathlib
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_FORBIDDEN_HOST_PREFIXES = (
    "/".join(("", "Volumes", "")),
    "/".join(("", "Users", "")),
)
_TEXT_SKIP_SUFFIXES = frozenset(
    {
        ".amf",
        ".bin",
        ".dylib",
        ".metallib",
        ".mlmodelc",
        ".o",
        ".png",
        ".pyc",
        ".safetensors",
        ".so",
        ".zip",
    }
)


def _iter_scanned_files(repo_root: pathlib.Path) -> list[pathlib.Path]:
    """Collect source and script paths subject to host-path hygiene checks."""
    files: list[pathlib.Path] = []
    for rel_dir in ("src", "tools/src", "python/src", "ci"):
        base = repo_root / rel_dir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix.lower() in _TEXT_SKIP_SUFFIXES:
                continue
            files.append(path)

    raw_bench_dir = repo_root / "docs" / "benchmarks" / "raw"
    if raw_bench_dir.is_dir():
        for path in sorted(raw_bench_dir.rglob("*.py")):
            if path.is_file() and "__pycache__" not in path.parts:
                files.append(path)
    return files


def find_forbidden_host_paths(
    paths: list[pathlib.Path],
    *,
    repo_root: pathlib.Path = REPO_ROOT,
) -> list[str]:
    """Return `relpath:line: prefix` violations for hardcoded local host paths."""
    violations: list[str] = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        try:
            rel = path.relative_to(repo_root).as_posix()
        except ValueError:
            rel = str(path)
        for lineno, line in enumerate(text.splitlines(), start=1):
            for prefix in _FORBIDDEN_HOST_PREFIXES:
                if prefix in line:
                    violations.append(f"{rel}:{lineno}: contains {prefix!r}")
    return violations


def find_shell_true_calls(
    paths: list[pathlib.Path],
    *,
    repo_root: pathlib.Path = REPO_ROOT,
) -> list[str]:
    """Return `relpath:line` violations for `shell=True` in Python ASTs."""
    violations: list[str] = []
    for path in paths:
        if path.suffix != ".py":
            continue
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        try:
            rel = path.relative_to(repo_root).as_posix()
        except ValueError:
            rel = str(path)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    violations.append(f"{rel}:{node.lineno}: shell=True")
    return violations


class TestRepoHygiene(unittest.TestCase):
    def test_no_hardcoded_host_paths_in_sources_or_raw_bench_scripts(self) -> None:
        scanned = _iter_scanned_files(REPO_ROOT)
        self.assertGreater(len(scanned), 0)
        violations = find_forbidden_host_paths(scanned, repo_root=REPO_ROOT)
        self.assertEqual(violations, [], msg="Hardcoded local host paths found:\n" + "\n".join(violations))

    def test_python_sources_and_raw_scripts_parse_without_shell_true(self) -> None:
        scanned = [p for p in _iter_scanned_files(REPO_ROOT) if p.suffix == ".py"]
        self.assertGreater(len(scanned), 0)
        violations = find_shell_true_calls(scanned, repo_root=REPO_ROOT)
        self.assertEqual(violations, [], msg="Forbidden shell=True calls:\n" + "\n".join(violations))

    def test_scanner_catches_synthetic_host_paths_and_shell_true(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            bad_vol = "/".join(("", "Volumes", "ExternalDrive", "model.amf"))
            bad_usr = "/".join(("", "Users", "dev", "model.amf"))
            bad_script = root / "bad.py"
            bad_script.write_text(
                f"import subprocess\nP1 = {bad_vol!r}\nP2 = {bad_usr!r}\nsubprocess.run(['echo'], shell=True)\n",
                encoding="utf-8",
            )
            host_hits = find_forbidden_host_paths([bad_script], repo_root=root)
            self.assertEqual(len(host_hits), 2)
            shell_hits = find_shell_true_calls([bad_script], repo_root=root)
            self.assertEqual(len(shell_hits), 1)


if __name__ == "__main__":
    unittest.main()

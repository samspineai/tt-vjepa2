"""Checks that need no Tenstorrent hardware: every file parses, every link in the docs resolves, and nothing
machine-specific slipped in. They do not prove the code is right on a chip; the README says what was measured."""

import ast
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".git", "__pycache__", ".pytest_cache"}


def files(*suffixes):
    return sorted(p for p in ROOT.rglob("*") if p.is_file() and p.suffix in suffixes and not SKIP & set(p.parts))


def rel(p):
    return str(p.relative_to(ROOT))


@pytest.mark.parametrize("path", files(".py"), ids=rel)
def test_python_file_parses(path):
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


@pytest.mark.parametrize("path", files(".sh"), ids=rel)
def test_shell_script_parses(path):
    done = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("path", files(".json"), ids=rel)
def test_json_file_loads(path):
    json.loads(path.read_text(encoding="utf-8"))


LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)|<img[^>]+src=\"([^\"]+)\"")


@pytest.mark.parametrize("path", files(".md"), ids=rel)
def test_relative_links_resolve(path):
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    for match in LINK.finditer(text):
        target = match.group(1) or match.group(2)
        if re.match(r"[a-z]+:|#", target):
            continue
        target = target.split("#")[0]
        assert (path.parent / target).exists(), f"{rel(path)} links to {target}, which is not in the repository"


MACHINE = re.compile(r"/home/[a-z]|/Users/[A-Za-z]|\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b|ssh [a-z]+@")


@pytest.mark.parametrize("path", files(".py", ".sh", ".md", ".txt", ".yml", ".yaml", ".toml", ".c", ".cpp", ".patch"), ids=rel)
def test_no_machine_specific_paths(path):
    if path.name == "test_repo.py":
        return
    hits = [line.strip()[:120] for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if MACHINE.search(line)]
    assert not hits, f"{rel(path)}: {hits[:3]}"

"""Ізольовані копії проєкту, застосування змін, запуск команд із тайм-аутом."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

IGNORE_NAMES = (
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    ".scannerwork",
    ".reeng",
    "node_modules",
    "*.pyc",
    ".coverage*",
)


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    seconds: float


def copy_tree(src: Path, dst: Path, *, keep_git: bool = False) -> Path:
    names = tuple(n for n in IGNORE_NAMES if not (keep_git and n == ".git"))
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*names))
    return dst


def new_sandbox(src: Path, parent: Path | None = None) -> Path:
    """Копія проєкту в тимчасовому каталозі; повертає шлях до кореня копії."""
    base = Path(tempfile.mkdtemp(prefix="reeng-sbx-", dir=str(parent) if parent else None))
    return copy_tree(Path(src), base / "p")


def drop_sandbox(path: Path) -> None:
    shutil.rmtree(Path(path).parent, ignore_errors=True)


def project_env(root: Path, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Середовище для запуску коду проєкту: корінь і src/ у PYTHONPATH."""
    env = dict(os.environ)
    paths = [str(root), str(root / "src")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTEST_ADDOPTS", None)
    if extra:
        env.update(extra)
    return env


def run_cmd(
    cmd: Sequence[str],
    cwd: Path,
    timeout: float,
    env: Mapping[str, str] | None = None,
) -> CmdResult:
    t0 = time.monotonic()
    try:
        p = subprocess.run(
            list(cmd),
            cwd=str(cwd),
            env=dict(env) if env is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return CmdResult(p.returncode, p.stdout, p.stderr, False, time.monotonic() - t0)
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return CmdResult(-9, out, err, True, time.monotonic() - t0)


def python_cmd(*args: str) -> list[str]:
    return [sys.executable, *args]


def replace_lines(text: str, start: int, end: int, new_code: str) -> str:
    """Замінює рядки start..end (з 1, включно) текстом new_code."""
    lines = text.splitlines(keepends=True)
    if not (1 <= start <= end <= len(lines)):
        raise ValueError(f"некоректний діапазон рядків {start}-{end} для файлу з {len(lines)} рядків")
    if new_code and not new_code.endswith("\n"):
        new_code += "\n"
    return "".join(lines[: start - 1]) + new_code + "".join(lines[end:])


def git(workdir: Path, *args: str, check: bool = True, timeout: float = 120) -> CmdResult:
    """Виклик git із фіксованим автором (щоб коміти працювали без глобальної конфігурації)."""
    cmd = [
        "git",
        "-c",
        "user.name=reeng",
        "-c",
        "user.email=reeng@localhost",
        "-c",
        "commit.gpgsign=false",
        *args,
    ]
    r = run_cmd(cmd, workdir, timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} завершився з кодом {r.returncode}: {r.stderr.strip()}")
    return r

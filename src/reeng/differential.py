"""Диференційне тестування: стара й нова версії функції на спільних входах (розділ 2.5)."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .sandbox import project_env, python_cmd, run_cmd

DRIVER = Path(__file__).with_name("_diff_driver.py")
MARK = "REENG_JSON:"


@dataclass
class DiffResult:
    status: str  # ok | mismatch | na | error
    examples: int = 0
    mismatches: list[dict] = field(default_factory=list)
    mismatch_count: int = 0
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _parse(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    return None


def split_symbol(symbol: str, module: str) -> str | None:
    """Ім'я функції верхнього рівня з повного імені; None для методів і вкладених об'єктів."""
    if not symbol.startswith(module + "."):
        return None
    name = symbol[len(module) + 1:]
    return name if name.isidentifier() else None


def run_differential(
    old_root: Path,
    new_root: Path,
    module: str,
    func: str,
    *,
    examples: int = 40,
    timeout: float = 90,
) -> DiffResult:
    """Порівнює поведінку ``module.func`` у двох деревах проєкту.

    Повертає status=``na``, якщо функцію не можна перевірити автоматично (методи, параметри
    без анотацій, недетермінованість тощо): це відсутність доказу, а не провал.
    """
    old_root, new_root = Path(old_root), Path(new_root)
    with tempfile.TemporaryDirectory(prefix="reeng-diff-") as td:
        pkl = Path(td) / "examples.pkl"
        r1 = run_cmd(python_cmd(str(DRIVER), "record", module, func, str(examples), str(pkl)),
                     old_root, timeout, env=project_env(old_root))
        js = _parse(r1.stdout)
        if r1.timed_out:
            return DiffResult("error", reason="тайм-аут під час запису еталонних результатів")
        if js is None:
            return DiffResult("error", reason=(r1.stderr.strip().splitlines() or ["невідома помилка"])[-1])
        if js["status"] != "recorded":
            return DiffResult(js["status"], reason=js.get("reason", ""))
        r2 = run_cmd(python_cmd(str(DRIVER), "replay", module, func, str(pkl)),
                     new_root, timeout, env=project_env(new_root))
        js2 = _parse(r2.stdout)
        if r2.timed_out:
            return DiffResult("mismatch", examples=js["examples"], reason="нова версія зависла на вхідних даних")
        if js2 is None:
            return DiffResult("error", reason=(r2.stderr.strip().splitlines() or ["невідома помилка"])[-1])
        return DiffResult(
            js2["status"], examples=js2.get("examples", 0), mismatches=js2.get("mismatches", []),
            mismatch_count=js2.get("mismatch_count", 0), reason=js2.get("reason", ""),
        )

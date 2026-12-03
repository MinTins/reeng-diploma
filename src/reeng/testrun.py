"""Запуск тестів проєкту (pytest) і розбір звіту JUnit."""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from .sandbox import project_env, python_cmd, run_cmd


@dataclass
class TestRun:
    __test__ = False  # щоб pytest не вважав клас тестовим

    ok: bool
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    passed_ids: list[str] = field(default_factory=list)
    failed_ids: list[str] = field(default_factory=list)
    seconds: float = 0.0
    timed_out: bool = False
    no_tests: bool = False
    output_tail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "TestRun":
        return TestRun(**d)


def _parse_junit(path: Path) -> tuple[list[str], list[str], int]:
    passed, failed, skipped = [], [], 0
    if not path.exists():
        return passed, failed, skipped
    root = ET.parse(path).getroot()
    for case in root.iter("testcase"):
        tid = f"{case.get('classname', '')}::{case.get('name', '')}"
        if case.find("failure") is not None or case.find("error") is not None:
            failed.append(tid)
        elif case.find("skipped") is not None:
            skipped += 1
        else:
            passed.append(tid)
    return passed, failed, skipped


def run_pytest(
    root: Path,
    paths: Sequence[str] = (),
    extra: Sequence[str] = (),
    timeout: float = 300,
) -> TestRun:
    """Запускає pytest у ``root``. ``ok`` — усі тести пройшли (і вони є, або їх немає зовсім)."""
    root = Path(root)
    with tempfile.TemporaryDirectory(prefix="reeng-junit-") as td:
        xml = Path(td) / "report.xml"
        # плагін langsmith (залежність langgraph) без потреби уповільнює старт pytest приблизно на 0,7 с
        cmd = python_cmd(
            "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:langsmith_plugin",
            f"--junitxml={xml}", *extra, *paths,
        )
        r = run_cmd(cmd, root, timeout, env=project_env(root))
        passed, failed, skipped = _parse_junit(xml)
    tail = "\n".join((r.stdout + "\n" + r.stderr).strip().splitlines()[-15:])
    # 0 — усе пройшло; 5 — тестів не зібрано
    no_tests = r.returncode == 5
    ok = (r.returncode == 0 or no_tests) and not r.timed_out
    return TestRun(
        ok=ok,
        passed=len(passed),
        failed=len(failed),
        errors=0 if r.returncode in (0, 1, 5) else 1,
        skipped=skipped,
        passed_ids=passed,
        failed_ids=failed,
        seconds=r.seconds,
        timed_out=r.timed_out,
        no_tests=no_tests,
        output_tail=tail,
    )


def regressions(before: TestRun, after: TestRun) -> list[str]:
    """Тести, що проходили до зміни, але не проходять (або зникли) після неї."""
    now_passed = set(after.passed_ids)
    return sorted(t for t in before.passed_ids if t not in now_passed)

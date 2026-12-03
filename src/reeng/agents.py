"""Агенти на основі LLM: Виконавець змін, Генератор тестів, LLM-суддя (розділи 2.2, 3.2).

Усі агенти отримують модель через інтерфейс ``ChatModel``; відповіді розбираються
жорстко (один блок коду / одне число), а некоректні відповіді відхиляються, а не «лагодяться».
"""

from __future__ import annotations

import ast
import difflib
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

from .llm import ChatModel
from .models import Candidate, Region
from .mutation import AstMutationBackend, MutationBackend, MutationResult
from .sandbox import drop_sandbox, new_sandbox, replace_lines
from .testrun import run_pytest

CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def extract_code(text: str) -> str | None:
    """Перший блок коду з відповіді; None, якщо блоку немає."""
    m = CODE_BLOCK.search(text)
    if not m:
        return None
    return m.group(1).rstrip() + "\n"


class PatchRejected(Exception):
    """Пропозицію моделі відхилено до верифікації (неправильна форма відповіді, зламаний інтерфейс)."""


@dataclass
class Patch:
    file: str
    start: int
    end: int
    new_end: int
    new_code: str
    new_text: str       # повний новий текст файлу
    diff: str
    diff_lines: int     # кількість доданих і видалених рядків


def _def_node(code: str, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name:
            return n
    return None


def _signature_key(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Параметри без анотацій: модернізація може додавати типи, але не міняти інтерфейс."""
    a = copy_args_without_annotations(node.args)
    return ast.dump(a)


def copy_args_without_annotations(args: ast.arguments) -> ast.arguments:
    import copy

    a = copy.deepcopy(args)
    for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs, *([a.vararg] if a.vararg else []), *([a.kwarg] if a.kwarg else [])]:
        arg.annotation = None
    return a


def build_patch(old_text: str, cand: Candidate, model_reply: str) -> Patch:
    """Перетворює відповідь моделі на перевірену зміну файлу (або піднімає PatchRejected)."""
    code = extract_code(model_reply)
    if code is None:
        raise PatchRejected("у відповіді моделі немає блоку коду")
    lines = old_text.splitlines()
    original_block = "\n".join(lines[cand.start - 1: cand.end])
    indent = re.match(r"[ \t]*", original_block).group(0)  # відступ першого рядка (декоратор або def)
    new_code = textwrap.indent(textwrap.dedent(code), indent) if indent else textwrap.dedent(code)
    name = cand.symbol.rsplit(".", 1)[-1]
    if indent:
        probe_new = _def_node(textwrap.dedent(new_code), name)
        probe_old = _def_node(textwrap.dedent(original_block), name)
    else:
        probe_new, probe_old = _def_node(new_code, name), _def_node(original_block, name)
    if probe_new is None:
        raise PatchRejected(f"у новому коді немає (коректного) визначення «{name}»")
    if probe_old is not None and _signature_key(probe_new) != _signature_key(probe_old):
        raise PatchRejected("змінено параметри функції (інтерфейс має лишитися незмінним)")
    new_text = replace_lines(old_text, cand.start, cand.end, new_code)
    try:
        ast.parse(new_text)
    except SyntaxError as e:
        raise PatchRejected(f"новий файл синтаксично некоректний: {e}") from e
    new_len = len(new_code.splitlines())
    diff = "".join(difflib.unified_diff(
        old_text.splitlines(keepends=True), new_text.splitlines(keepends=True),
        fromfile=f"a/{cand.file}", tofile=f"b/{cand.file}", n=2,
    ))
    changed = sum(1 for ln in diff.splitlines() if ln[:1] in "+-" and not ln.startswith(("+++", "---")))
    return Patch(cand.file, cand.start, cand.end, cand.start + new_len - 1, new_code, new_text, diff, changed)


# ------------------------------------------------------------------ Виконавець змін

EXECUTOR_SYSTEM = (
    "You are a careful senior Python engineer performing behavior-preserving code reengineering. "
    "Keep the function name, the parameters (names, order, defaults) and the observable behavior "
    "(return values, raised exception types, in-place side effects) exactly the same. "
    "Make the smallest change that resolves the listed findings. Do not touch other functions. "
    "Reply with ONE fenced ```python block containing the complete new definition "
    "(including decorators and any module-level constants it needs) and nothing else."
)

KIND_HINT = {
    "refactor": "Task: refactor to remove the findings (e.g. reduce branching, remove duplication).",
    "modernize": "Task: modernize (current stdlib APIs, type hints, idioms) without changing behavior.",
}


class Executor:
    """Виконавець змін: пропонує нову версію однієї функції."""

    def __init__(self, model: ChatModel):
        self.model = model

    def prompt(self, old_text: str, cand: Candidate) -> str:
        code = "\n".join(old_text.splitlines()[cand.start - 1: cand.end])
        findings = "\n".join(
            f"- [{i.rule}] line {i.line}: {i.message}" for i in cand.issues
        ) or "- (no findings listed)"
        return (
            f"{KIND_HINT.get(cand.kind, KIND_HINT['refactor'])}\n"
            f"File: {cand.file}; symbol: {cand.symbol}; lines {cand.start}-{cand.end}.\n"
            f"Findings:\n{findings}\n\nCurrent definition:\n```python\n{code}\n```\n"
        )

    def propose(self, workdir: Path, cand: Candidate) -> Patch:
        old_text = (Path(workdir) / cand.file).read_text(encoding="utf-8")
        reply = self.model.complete(EXECUTOR_SYSTEM, self.prompt(old_text, cand))
        return build_patch(old_text, cand, reply)


# ------------------------------------------------------------------ Генератор тестів

TESTGEN_SYSTEM = (
    "You write pytest characterization tests: they pin the CURRENT behavior of the given Python "
    "function, even if that behavior looks odd. Cover every branch and boundary value. "
    "Assert exact results derived from the code; no randomness, no I/O, no mocks. "
    "Import only from the package under test. "
    "Reply with ONE fenced ```python block containing a complete pytest module and nothing else."
)


@dataclass
class SafetyNet:
    code: str
    rel_path: str
    n_tests: int
    mutation_score: float | None
    rounds: int
    notes: list[str] = field(default_factory=list)


def _test_functions(code: str) -> list[str]:
    try:
        return [n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name.startswith("test")]
    except SyntaxError:
        return []


def drop_tests(code: str, names: set[str]) -> str:
    """Видаляє з модуля тестові функції з іменами names."""
    tree = ast.parse(code)
    tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name in names)]
    return ast.unparse(tree) + "\n"


class TestGenerator:
    """Генератор тестів: тести фіксують поточну поведінку; перевіряються мутаційно, доповнюються за вцілілими."""

    __test__ = False

    def __init__(self, model: ChatModel, backend: MutationBackend | None = None,
                 rounds: int = 1, target_score: float = 0.8, timeout: float = 120):
        self.model = model
        self.backend = backend or AstMutationBackend(max_mutants=12)
        self.rounds = rounds
        self.target_score = target_score
        self.timeout = timeout

    def _prompt(self, old_text: str, cand: Candidate, previous: str | None, survivors) -> str:
        code = "\n".join(old_text.splitlines()[cand.start - 1: cand.end])
        base = (
            f"Package module: {cand.file} (import path of the symbol: {cand.symbol}).\n"
            f"Function under test:\n```python\n{code}\n```\n"
        )
        if previous is None:
            return base
        surv = "\n".join(f"- line {m.line}: {m.operator}: {m.description}" for m in survivors[:12])
        return (
            base + f"\nCurrent tests:\n```python\n{previous}\n```\n"
            f"These code mutations are NOT detected by the tests:\n{surv}\n"
            "Return the complete improved test module that also detects them."
        )

    def generate(self, workdir: Path, cand: Candidate) -> SafetyNet | None:
        workdir = Path(workdir)
        old_text = (workdir / cand.file).read_text(encoding="utf-8")
        rel = f"tests/test_reeng_{cand.id}.py"
        sbx = new_sandbox(workdir)
        notes: list[str] = []
        try:
            code, survivors, best, rounds_done = None, [], None, 0
            for rnd in range(self.rounds + 1):
                reply = self.model.complete(TESTGEN_SYSTEM, self._prompt(old_text, cand, code, survivors))
                new_code = extract_code(reply)
                if new_code is None or not _test_functions(new_code):
                    notes.append(f"раунд {rnd}: модель не повернула тестів")
                    break
                path = sbx / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(new_code, encoding="utf-8")
                run = run_pytest(sbx, [rel], timeout=self.timeout)  # мають проходити на СТАРІЙ версії
                if run.failed_ids:
                    bad = {t.split("::")[-1].split("[")[0] for t in run.failed_ids}
                    notes.append(f"раунд {rnd}: видалено тести, що не фіксують поточну поведінку: {sorted(bad)}")
                    new_code = drop_tests(new_code, bad)
                    if not _test_functions(new_code):
                        break
                    path.write_text(new_code, encoding="utf-8")
                elif run.timed_out or not run.ok:
                    notes.append(f"раунд {rnd}: тести не виконались ({run.output_tail.splitlines()[-1:]})")
                    break
                code, rounds_done = new_code, rnd
                res: MutationResult = self.backend.score(sbx, Region(cand.file, cand.start, cand.end))
                best = res.score
                survivors = res.survivors
                if res.score is None or res.score >= self.target_score or not res.survivors:
                    break
            if code is None:
                return None
            return SafetyNet(code, rel, len(_test_functions(code)), best, rounds_done, notes)
        finally:
            drop_sandbox(sbx)


# ------------------------------------------------------------------ LLM-суддя

JUDGE_SYSTEM = (
    "You are an independent code reviewer. Decide whether the modified Python code preserves "
    "the observable behavior of the original (return values, exceptions, side effects), "
    "paying attention to boundary conditions. "
    "Answer in two lines: 'SCORE: <number from 0 to 1>' (probability that behavior is preserved) "
    "and 'REASON: <one sentence>'."
)
SCORE_RE = re.compile(r"SCORE:\s*([01](?:\.\d+)?)")


class Judge:
    """Незалежний LLM-суддя; має бути іншою моделлю, ніж Виконавець змін."""

    def __init__(self, model: ChatModel):
        self.model = model

    def score(self, cand: Candidate, diff: str) -> float | None:
        reply = self.model.complete(
            JUDGE_SYSTEM, f"Symbol: {cand.symbol}\nUnified diff of the change:\n```diff\n{diff}\n```\n"
        )
        m = SCORE_RE.search(reply)
        if not m:
            return None
        return max(0.0, min(1.0, float(m.group(1))))

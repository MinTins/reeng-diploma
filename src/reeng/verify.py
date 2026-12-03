"""Єдиний шар верифікації: збирає докази про одну зміну й повертає ``Evidence`` (розділи 2.5, 3.3).

Порядок перевірок — від дешевих і вирішальних до дорогих: тести проєкту → тести-страховка →
диференційне тестування → повторний аналіз якості → мутаційна перевірка ділянки → LLM-суддя.
Контрприклад зупиняє конвеєр одразу (решта перевірок пропускається й фіксується в ``skipped``).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .agents import Judge, Patch, SafetyNet
from .analysis import module_name
from .differential import run_differential, split_symbol
from .models import Candidate, Issue, Region
from .mutation import MutationBackend
from .quality import QualityProvider
from .sandbox import drop_sandbox, new_sandbox
from .testrun import TestRun, regressions, run_pytest
from .trust import Evidence, TrustModel


def compare_issues(before: list[Issue], after: list[Issue], cand: Candidate, patch: Patch) -> tuple[float | None, int]:
    """Частка усунутих цільових зауважень і кількість нових у ділянці зміни (порівняння за правилами)."""
    region_after = [
        i for i in after
        if i.file == cand.file and i.line is not None and patch.start <= i.line <= patch.new_end
    ]
    cb, ca = Counter(i.rule for i in before), Counter(i.rule for i in region_after)
    total = sum(cb.values())
    new = sum(max(0, ca[r] - cb.get(r, 0)) for r in ca)
    if total == 0:
        return None, new
    resolved = sum(max(0, cb[r] - ca.get(r, 0)) for r in cb)
    return resolved / total, new


def verify_change(
    workdir: Path,
    cand: Candidate,
    patch: Patch,
    safety: SafetyNet | None,
    baseline: TestRun,
    *,
    quality: QualityProvider,
    mutation: MutationBackend,
    judge: Judge | None,
    trust_model: TrustModel,
    diff_examples: int = 40,
    test_timeout: float = 120,
) -> Evidence:
    ev = Evidence()
    workdir = Path(workdir)
    sbx = new_sandbox(workdir)

    def stop(*remaining: str) -> Evidence:
        ev.skipped = list(remaining)
        return ev

    try:
        (sbx / patch.file).write_text(patch.new_text, encoding="utf-8")

        run = run_pytest(sbx, timeout=test_timeout)
        ev.tests_ok = bool(run.ok and not run.timed_out)
        ev.test_regressions = len(regressions(baseline, run))
        if trust_model.hard_fail(ev):
            return stop("safety", "differential", "quality", "mutation", "judge")

        if safety is not None:
            sp = sbx / safety.rel_path
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(safety.code, encoding="utf-8")
            srun = run_pytest(sbx, [safety.rel_path], timeout=test_timeout)
            ev.safety_ok = bool(srun.ok and srun.passed > 0)
            ev.safety_tests = srun.passed
            if trust_model.hard_fail(ev):
                return stop("differential", "quality", "mutation", "judge")

        module = module_name(Path(cand.file))
        func = split_symbol(cand.symbol, module)
        if func:
            d = run_differential(workdir, sbx, module, func, examples=diff_examples)
            ev.diff_status, ev.diff_examples = d.status, d.examples
            if trust_model.hard_fail(ev):
                return stop("quality", "mutation", "judge")

        ev.resolved_ratio, ev.new_issues = compare_issues(cand.issues, quality.issues(sbx), cand, patch)

        res = mutation.score(sbx, Region(patch.file, patch.start, patch.new_end))
        ev.mutation_score, ev.mutants_total = res.score, res.total

        if judge is not None:
            ev.judge_score = judge.score(cand, patch.diff)
        return ev
    finally:
        drop_sandbox(sbx)

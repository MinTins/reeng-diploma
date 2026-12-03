"""Докази верифікації та індекс довіри (розділ 2.5, 3.3).

Індекс довіри T ∈ [0,1] — оцінка ймовірності того, що зміна зберігає поведінку й не
погіршує якість. Він збирається з кількох незалежних доказів:

    logit = b + Σ_k w_k · x_k,      T = σ(a·logit + c)     (a, c — калібрування за Платтом)

де x_k ∈ [−1, 1] — нормований внесок k-го доказу (+1 — підтримує, 0 — немає даних,
−1 — спростовує). Контрприклади (розбіжність на диференційних входах, регресія тестів)
не «зважуються», а відхиляють зміну одразу: T = 0.

Початкові ваги w_k та зсув b — апріорні, підібрані вручну для налагодження конвеєра.
Вони НЕ є результатом експерименту й мають бути відкалібровані (calibration.py).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Mapping

DEFAULT_WEIGHTS: Mapping[str, float] = {
    "tests": 1.0,
    "safety": 0.5,
    "mutation": 2.0,
    "differential": 1.5,
    "sonar": 0.8,
    "judge": 1.0,
}
DEFAULT_BIAS = -1.0


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass
class Evidence:
    tests_ok: bool | None = None          # тести проєкту після зміни
    test_regressions: int = 0             # тести, що проходили до зміни й не проходять після
    safety_ok: bool | None = None         # характеризаційні тести на новій версії
    safety_tests: int = 0
    mutation_score: float | None = None   # частка вбитих мутантів у ділянці зміни
    mutants_total: int = 0
    diff_status: str = "na"               # ok | mismatch | na | error
    diff_examples: int = 0
    resolved_ratio: float | None = None   # частка усунутих цільових зауважень (повторний аналіз)
    new_issues: int = 0                   # нові зауваження в ділянці зміни
    judge_score: float | None = None      # оцінка LLM-судді (інша модель), 0..1
    skipped: list[str] = field(default_factory=list)  # перевірки, пропущені через ранню відмову

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: Mapping) -> "Evidence":
        return Evidence(**dict(d))


@dataclass(frozen=True)
class TrustModel:
    weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    bias: float = DEFAULT_BIAS
    calib_a: float = 1.0
    calib_c: float = 0.0

    def hard_fail(self, e: Evidence) -> str | None:
        if e.tests_ok is False:
            return "тести проєкту не проходять після зміни"
        if e.test_regressions > 0:
            return f"регресія у тестах проєкту ({e.test_regressions})"
        if e.safety_ok is False:
            return "характеризаційні тести не проходять на новій версії"
        if e.diff_status == "mismatch":
            return "диференційне тестування виявило розбіжність поведінки"
        return None

    def features(self, e: Evidence) -> dict[str, float]:
        x: dict[str, float] = {}
        x["tests"] = 1.0 if (e.tests_ok is True and e.test_regressions == 0) else 0.0
        x["safety"] = 1.0 if (e.safety_ok is True and e.safety_tests > 0) else 0.0
        x["mutation"] = 0.0 if e.mutation_score is None else 2.0 * e.mutation_score - 1.0
        x["differential"] = math.tanh(e.diff_examples / 30.0) if e.diff_status == "ok" else 0.0
        if e.resolved_ratio is None:
            x["sonar"] = 0.0
        else:
            x["sonar"] = max(-1.0, min(1.0, 2.0 * e.resolved_ratio - 1.0 - min(1.0, e.new_issues / 2.0)))
        x["judge"] = 0.0 if e.judge_score is None else 2.0 * e.judge_score - 1.0
        return x

    def contributions(self, e: Evidence) -> dict[str, float]:
        x = self.features(e)
        return {k: self.weights.get(k, 0.0) * v for k, v in x.items()}

    def logit(self, e: Evidence) -> float:
        return self.bias + sum(self.contributions(e).values())

    def trust(self, e: Evidence) -> float:
        if self.hard_fail(e) is not None:
            return 0.0
        return sigmoid(self.calib_a * self.logit(e) + self.calib_c)

    def with_calibration(self, a: float, c: float) -> "TrustModel":
        return TrustModel(self.weights, self.bias, a, c)

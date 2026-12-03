"""Планувальник: жадібний добір змін під обмеження (розділ 2.4).

Задача: максимізувати сумарне зниження техборгу  Σ B_i·x_i  за умов
Σ c_i·x_i ≤ C (вартість), Σ a_i·x_i ≤ A (увага людини), Σ rho_i·x_i ≤ R (апріорний ризик),
x_i ∈ {0,1}, і зміни з перетином ділянок коду не обираються одночасно.

Жадібне правило: впорядкувати за  B_i / (ε + λ_r·rho_i/R + λ_c·c_i/C + λ_a·a_i/A)
і брати, поки вміщується. Додатково порівнюємо з найкращою одиночною зміною.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Sequence

from .models import Candidate

EPS = 1e-9


@dataclass(frozen=True)
class Budget:
    cost: float
    attention: float
    risk: float


@dataclass(frozen=True)
class Weights:
    risk: float = 1.0
    cost: float = 1.0
    attention: float = 1.0


@dataclass
class Plan:
    items: list[Candidate]
    skipped: dict[str, str] = field(default_factory=dict)

    @property
    def benefit(self) -> float:
        return sum(c.benefit for c in self.items)

    @property
    def used(self) -> dict[str, float]:
        return {
            "cost": sum(c.cost for c in self.items),
            "attention": sum(c.attention for c in self.items),
            "risk": sum(c.prior_risk for c in self.items),
        }

    def ids(self) -> list[str]:
        return [c.id for c in self.items]


def overlaps(a: Candidate, b: Candidate) -> bool:
    return a.file == b.file and not (a.end < b.start or b.end < a.start)


def score(c: Candidate, b: Budget, w: Weights = Weights()) -> float:
    den = (
        EPS
        + w.risk * c.prior_risk / max(b.risk, EPS)
        + w.cost * c.cost / max(b.cost, EPS)
        + w.attention * c.attention / max(b.attention, EPS)
    )
    return c.benefit / den


def _fits(used: dict[str, float], c: Candidate, b: Budget) -> str | None:
    if used["cost"] + c.cost > b.cost + EPS:
        return "перевищено бюджет вартості"
    if used["attention"] + c.attention > b.attention + EPS:
        return "перевищено бюджет уваги людини"
    if used["risk"] + c.prior_risk > b.risk + EPS:
        return "перевищено бюджет апріорного ризику"
    return None


def greedy_plan(cands: Sequence[Candidate], budget: Budget, weights: Weights = Weights()) -> Plan:
    ordered = sorted(cands, key=lambda c: (-score(c, budget, weights), c.id))
    chosen: list[Candidate] = []
    skipped: dict[str, str] = {}
    used = {"cost": 0.0, "attention": 0.0, "risk": 0.0}
    for c in ordered:
        if c.benefit <= 0:
            skipped[c.id] = "нульовий виграш"
            continue
        clash = next((o for o in chosen if overlaps(o, c)), None)
        if clash is not None:
            skipped[c.id] = f"перетин з {clash.id}"
            continue
        why = _fits(used, c, budget)
        if why:
            skipped[c.id] = why
            continue
        chosen.append(c)
        used["cost"] += c.cost
        used["attention"] += c.attention
        used["risk"] += c.prior_risk

    # найкраща одиночна зміна, що вміщується (захист від випадку «дрібниці витісняють велику зміну»)
    zero = {"cost": 0.0, "attention": 0.0, "risk": 0.0}
    singles = [c for c in cands if c.benefit > 0 and _fits(zero, c, budget) is None]
    if singles:
        best = max(singles, key=lambda c: (c.benefit, c.id))
        if best.benefit > sum(c.benefit for c in chosen) + EPS:
            skipped = {c.id: "замінено найкращою одиночною зміною" for c in cands if c.id != best.id}
            return Plan([best], skipped)
    return Plan(chosen, skipped)


def exact_plan(cands: Sequence[Candidate], budget: Budget, max_n: int = 18) -> Plan:
    """Повний перебір (для оцінки відставання жадібного алгоритму на малих задачах)."""
    if len(cands) > max_n:
        raise ValueError(f"повний перебір підтримується лише до {max_n} кандидатів")
    best: tuple[float, tuple[Candidate, ...]] = (0.0, ())
    idx = list(range(len(cands)))
    for k in range(1, len(cands) + 1):
        for comb in combinations(idx, k):
            subset = [cands[i] for i in comb]
            if (
                sum(c.cost for c in subset) > budget.cost + EPS
                or sum(c.attention for c in subset) > budget.attention + EPS
                or sum(c.prior_risk for c in subset) > budget.risk + EPS
            ):
                continue
            if any(overlaps(a, b) for a, b in combinations(subset, 2)):
                continue
            total = sum(c.benefit for c in subset)
            if total > best[0] + EPS:
                best = (total, tuple(subset))
    return Plan(list(best[1]))

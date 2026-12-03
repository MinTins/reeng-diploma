"""Спільні типи даних системи."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

ChangeKind = Literal["refactor", "modernize"]


@dataclass(frozen=True)
class Issue:
    """Зауваження до коду (SonarQube Cloud або локальний замінник)."""

    key: str
    rule: str
    file: str  # шлях відносно кореня репозиторію, роздільник «/»
    line: int | None
    message: str
    effort_min: float  # оцінка трудомісткості усунення, хвилини
    end_line: int | None = None


@dataclass(frozen=True)
class Region:
    """Ділянка файлу (рядки нумеруються з 1, межі включно)."""

    file: str
    start: int
    end: int


@dataclass
class Candidate:
    """Кандидат у зміни: функція разом із зауваженнями до неї.

    Позначення збігаються зі специфікацією моделі (docs/model_spec.md):
    benefit = B_i, prior_risk = rho_i, cost = c_i, attention = a_i, radius = r_i.
    """

    id: str
    file: str
    symbol: str  # «пакет.модуль.функція» або «пакет.модуль.Клас.метод»
    start: int
    end: int
    issues: list[Issue]
    benefit: float
    prior_risk: float
    cost: float
    attention: float
    radius: float
    kind: ChangeKind = "refactor"

    @property
    def region(self) -> Region:
        return Region(self.file, self.start, self.end)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Candidate":
        data = dict(d)
        data["issues"] = [Issue(**i) for i in data.get("issues", [])]
        return Candidate(**data)

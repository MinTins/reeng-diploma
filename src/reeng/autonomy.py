"""Політика автономності: глибина перевірки людиною за індексом довіри та радіусом впливу (розділ 2.6).

Маршрути (від найменшої до найбільшої довіри):
    REJECT        — зміну відхилено автоматично (є контрприклад або T < reject_below);
    REVIEW_DEEP   — Pull Request, обов'язковий повний перегляд;
    REVIEW_LIGHT  — Pull Request зі стислою таблицею доказів;
    AUTO_ACCEPT   — зміна приймається без людини.

Поріг автоматичного прийняття зростає з радіусом впливу r: τ(r) = accept_base + slope·r,
а за r > max_auto_radius автоматично не приймається нічого. Значення за замовчуванням —
початкові; їх підбирають в експерименті (гіпотеза H3).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Route(str, Enum):
    REJECT = "reject"
    REVIEW_DEEP = "review_deep"
    REVIEW_LIGHT = "review_light"
    AUTO_ACCEPT = "auto_accept"


RANK = {Route.REJECT: 0, Route.REVIEW_DEEP: 1, Route.REVIEW_LIGHT: 2, Route.AUTO_ACCEPT: 3}


@dataclass(frozen=True)
class AutonomyPolicy:
    reject_below: float = 0.30
    deep_below: float = 0.65
    accept_base: float = 0.90
    accept_slope: float = 0.08
    max_auto_radius: float = 0.50
    light_weight: float = 0.3  # частка уваги, потрібна для легкого перегляду (відносно повного)
    deep_weight: float = 1.0

    def accept_threshold(self, radius: float) -> float:
        return min(0.999, self.accept_base + self.accept_slope * radius)

    def route(self, trust: float, radius: float, hard_fail: bool = False) -> Route:
        if hard_fail or trust < self.reject_below:
            return Route.REJECT
        if radius <= self.max_auto_radius and trust >= self.accept_threshold(radius):
            return Route.AUTO_ACCEPT
        if trust < self.deep_below:
            return Route.REVIEW_DEEP
        return Route.REVIEW_LIGHT

    def attention(self, route: Route, diff_lines: int) -> float:
        """Витрати уваги людини (рядки diff, зважені глибиною перегляду)."""
        if route is Route.REVIEW_DEEP:
            return self.deep_weight * diff_lines
        if route is Route.REVIEW_LIGHT:
            return self.light_weight * diff_lines
        return 0.0

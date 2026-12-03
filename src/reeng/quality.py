"""Постачальники зауважень до якості коду: SonarQube Cloud (sonar.py) або локальний замінник."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .analysis import collect_model, proxy_issues
from .models import Issue


class QualityProvider(Protocol):
    def issues(self, root: Path) -> list[Issue]: ...


class ProxyQualityProvider:
    """Офлайн-замінник: функції зі складністю понад поріг (див. analysis.proxy_issues)."""

    def __init__(self, threshold: int = 10, minutes_per_point: float = 5.0):
        self.threshold = threshold
        self.minutes_per_point = minutes_per_point

    def issues(self, root: Path) -> list[Issue]:
        return proxy_issues(collect_model(Path(root)), self.threshold, self.minutes_per_point)

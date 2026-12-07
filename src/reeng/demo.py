"""Демонстраційний сценарій на іграшковому проєкті (examples/toy_shop).

УВАГА: відповіді «моделей» тут ЗАПИСАНІ ЗАЗДАЛЕГІДЬ (ScriptedModel). Сценарій показує, як працює
конвеєр (аналіз → план → зміни → докази → маршрут → людина → відновлення з контрольної точки),
і НЕ є експериментальним результатом: жодної реальної LLM або SonarQube Cloud тут не викликано.

Три зміни підібрано так, щоб показати різні маршрути:
* shipping_cost — коректний рефакторинг, добре покритий тестами → автоприйняття;
* apply_discount — зміна з помилкою на межі (qty > 10 замість qty >= 10): тести проєкту проходять,
  але диференційне тестування знаходить розбіжність → відхилення;
* summarize — коректний рефакторинг зі слабкими тестами → перегляд людиною.
"""

from __future__ import annotations

from pathlib import Path

from .agents import Executor, Judge, TestGenerator
from .graph import Services, resume_campaign, run_campaign
from .llm import ScriptedModel
from .mutation import AstMutationBackend
from .planner import Budget
from .quality import ProxyQualityProvider
from .review import FileReviewChannel, ReviewChannel

SHIPPING_NEW = '''```python
_RATES = {"UA": (3.0, 5.0, 8.0), "EU": (9.0, 14.0, 20.0)}
_DEFAULT_RATES = (15.0, 25.0, 40.0)


def shipping_cost(weight: float, zone: str, express: bool) -> float:
    """Вартість доставки за вагою, зоною й терміновістю."""
    if weight <= 0:
        return 0.0
    light, medium, heavy = _RATES.get(zone, _DEFAULT_RATES)
    base = light if weight <= 1 else medium if weight <= 5 else heavy
    if express:
        base = base * 1.5
    return round(base, 2)
```'''

DISCOUNT_BUGGY = '''```python
def apply_discount(price: float, qty: int, loyalty: int) -> float:
    """Сума позиції зі знижкою за кількістю та лояльністю."""
    if price <= 0 or qty <= 0:
        return 0.0
    vip = loyalty >= 3
    if qty > 10:
        rate = 0.15 if vip else 0.10
    elif qty >= 5:
        rate = 0.08 if vip else 0.05
    else:
        rate = 0.03 if vip else 0.0
    return round(price * qty * (1 - rate), 2)
```'''

SUMMARIZE_NEW = '''```python
def summarize(prices):
    """Підсумок за списком цін: кількість, сума, середнє, мінімум і максимум."""
    count = len(prices)
    total = sum(prices, 0.0)
    avg = total / count if count else 0.0
    return {
        "count": count,
        "total": round(total, 2),
        "avg": round(avg, 2),
        "min": min(prices) if prices else None,
        "max": max(prices) if prices else None,
    }
```'''

TESTS_SHIPPING_WEAK = '''```python
from toy_shop.pricing import shipping_cost


def test_zero_weight():
    assert shipping_cost(0, "UA", False) == 0.0


def test_ua_light():
    assert shipping_cost(1, "UA", False) == 3.0
```'''

TESTS_SHIPPING_FULL = '''```python
import pytest

from toy_shop.pricing import shipping_cost


@pytest.mark.parametrize(
    "w, z, e, expected",
    [
        (0, "UA", False, 0.0),
        (1, "UA", False, 3.0),
        (1.5, "UA", False, 5.0),
        (5, "UA", False, 5.0),
        (5.5, "UA", False, 8.0),
        (1, "EU", False, 9.0),
        (5, "EU", False, 14.0),
        (5.5, "EU", True, 30.0),
        (1, "US", False, 15.0),
        (5, "US", False, 25.0),
        (6, "US", False, 40.0),
        (2, "US", True, 37.5),
    ],
)
def test_shipping_table(w, z, e, expected):
    assert shipping_cost(w, z, e) == expected
```'''

TESTS_DISCOUNT = '''```python
from toy_shop.pricing import apply_discount


def test_discount_single():
    assert apply_discount(100.0, 1, 0) == 100.0


def test_discount_bulk():
    assert apply_discount(10.0, 20, 0) == 180.0


def test_discount_bulk_loyal():
    assert apply_discount(10.0, 20, 5) == 170.0
```'''

TESTS_SUMMARIZE = '''```python
from toy_shop.report import summarize


def test_summarize_three():
    assert summarize([1.0, 2.0, 3.0]) == {"count": 3, "total": 6.0, "avg": 2.0, "min": 1.0, "max": 3.0}
```'''


def executor_script(system: str, user: str) -> str:
    if "def shipping_cost" in user:
        return SHIPPING_NEW
    if "def apply_discount" in user:
        return DISCOUNT_BUGGY
    if "def summarize" in user:
        return SUMMARIZE_NEW
    return "немає блоку коду"


def testgen_script(system: str, user: str) -> str:
    improving = "NOT detected" in user
    if "def shipping_cost" in user:
        return TESTS_SHIPPING_FULL if improving else TESTS_SHIPPING_WEAK
    if "def apply_discount" in user:
        return TESTS_DISCOUNT
    if "def summarize" in user:
        return TESTS_SUMMARIZE
    return "немає блоку коду"


def judge_script(system: str, user: str) -> str:
    if "shipping_cost" in user:
        return "SCORE: 0.95\nREASON: table lookup is equivalent to the branches."
    if "apply_discount" in user:
        return "SCORE: 0.85\nREASON: looks equivalent."  # суддя помилково «не помітив» зсув межі
    return "SCORE: 0.30\nREASON: empty-list and None handling may differ."


def scripted_services(review: ReviewChannel) -> Services:
    return Services(
        executor=Executor(ScriptedModel("scripted-executor", executor_script)),
        testgen=TestGenerator(ScriptedModel("scripted-testgen", testgen_script),
                              backend=AstMutationBackend(max_mutants=10, timeout=30), rounds=1),
        judge=Judge(ScriptedModel("scripted-judge", judge_script)),
        review=review,
        quality=ProxyQualityProvider(threshold=5),
        mutation=AstMutationBackend(max_mutants=10, timeout=30),
        budget=Budget(cost=20.0, attention=200.0, risk=6.0),
        diff_examples=40,
    )


def run_demo(repo: Path, out: Path, *, auto_verdict: str | None = "merge", trace=None) -> dict:
    """Запускає демонстрацію. Якщо є зміна для людини, зупиняється, потім (за auto_verdict) дописує вердикт
    і відновлює кампанію з контрольної точки новим об'єктом графа — так перевіряється стійкість до перезапуску."""
    out = Path(out)
    channel = FileReviewChannel(out / "reviews")
    svc = scripted_services(channel)
    svc.trace = trace
    first = run_campaign(repo, out / "run", svc, wait=False)
    if first["status"] != "awaiting_review" or auto_verdict is None:
        return first
    handle = first["pending"]["handle"]
    (out / "reviews" / f"{handle}.verdict").write_text(auto_verdict + "\nдемонстрація: вердикт записано автоматично\n",
                                                     encoding="utf-8")
    svc2 = scripted_services(FileReviewChannel(out / "reviews"))
    svc2.trace = trace
    return resume_campaign(out / "run", svc2, wait=False)

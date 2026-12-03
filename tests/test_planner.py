from hypothesis import given, settings, strategies as st

from reeng.models import Candidate
from reeng.planner import Budget, Weights, exact_plan, greedy_plan, overlaps, score


def cand(i, benefit, risk=0.1, cost=1.0, att=10.0, file="a.py", start=1, end=10):
    return Candidate(id=f"c{i}", file=file, symbol=f"m.f{i}", start=start, end=end, issues=[], benefit=benefit,
                     prior_risk=risk, cost=cost, attention=att, radius=0.0)


BIG = Budget(cost=100, attention=1000, risk=100)


def test_orders_by_benefit_per_resource():
    cheap = cand(1, 10, cost=1, start=1, end=5)
    pricey = cand(2, 10, cost=5, start=10, end=20)
    plan = greedy_plan([pricey, cheap], BIG)
    assert plan.ids() == ["c1", "c2"]
    assert score(cheap, BIG) > score(pricey, BIG)


def test_budget_limits_and_reasons():
    cs = [cand(i, 10 + i, cost=3, start=i * 100, end=i * 100 + 5) for i in range(5)]
    plan = greedy_plan(cs, Budget(cost=7, attention=1000, risk=100))
    assert len(plan.items) == 2
    assert all("вартості" in why for why in plan.skipped.values())


def test_overlapping_changes_are_not_both_chosen():
    a = cand(1, 10, start=1, end=10)
    b = cand(2, 9, start=5, end=15)
    c = cand(3, 8, file="other.py", start=5, end=15)
    plan = greedy_plan([a, b, c], BIG)
    assert set(plan.ids()) == {"c1", "c3"}
    assert plan.skipped["c2"].startswith("перетин")
    assert overlaps(a, b) and not overlaps(a, c)


def test_best_single_beats_many_small():
    big = cand(1, 100, cost=9, start=1, end=5)
    smalls = [cand(i, 6, cost=1, start=i * 50, end=i * 50 + 5) for i in range(2, 6)]
    plan = greedy_plan([big, *smalls], Budget(cost=9, attention=1000, risk=100))
    assert plan.ids() == ["c1"]
    assert plan.benefit == 100


def test_zero_benefit_skipped():
    plan = greedy_plan([cand(1, 0)], BIG)
    assert plan.items == [] and "c1" in plan.skipped


@st.composite
def instances(draw):
    n = draw(st.integers(1, 9))
    cs = []
    for i in range(n):
        start = draw(st.integers(1, 60))
        cs.append(cand(
            i, draw(st.floats(0, 100)), risk=draw(st.floats(0, 1)), cost=draw(st.floats(0.1, 5)),
            att=draw(st.floats(1, 50)), file=draw(st.sampled_from(["a.py", "b.py"])),
            start=start, end=start + draw(st.integers(0, 20))))
    b = Budget(cost=draw(st.floats(1, 15)), attention=draw(st.floats(10, 150)), risk=draw(st.floats(0.5, 4)))
    return cs, b


@settings(max_examples=60, deadline=None)
@given(instances())
def test_plan_is_always_feasible_and_not_worse_than_best_single(inst):
    cs, b = inst
    plan = greedy_plan(cs, b, Weights())
    used = plan.used
    assert used["cost"] <= b.cost + 1e-6 and used["attention"] <= b.attention + 1e-6 and used["risk"] <= b.risk + 1e-6
    assert not any(overlaps(x, y) for i, x in enumerate(plan.items) for y in plan.items[i + 1:])
    feasible = [c for c in cs if c.cost <= b.cost and c.attention <= b.attention and c.prior_risk <= b.risk]
    if feasible:
        assert plan.benefit >= max(c.benefit for c in feasible) - 1e-6


@settings(max_examples=30, deadline=None)
@given(instances())
def test_greedy_never_beats_exact(inst):
    cs, b = inst
    g, e = greedy_plan(cs, b), exact_plan(cs, b)
    assert g.benefit <= e.benefit + 1e-6


def test_exact_plan_limit():
    import pytest

    with pytest.raises(ValueError):
        exact_plan([cand(i, 1) for i in range(30)], BIG)

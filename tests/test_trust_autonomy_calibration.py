"""Тести індексу довіри, політики автономності та калібрування."""

import math
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import reeng.calibration as calib
from reeng.autonomy import RANK, AutonomyPolicy, Route
from reeng.calibration import auroc, brier, cross_val_calibrated, fit_platt, group_folds
from reeng.trust import DEFAULT_BIAS, Evidence, TrustModel, sigmoid

GOOD = Evidence(tests_ok=True, safety_ok=True, safety_tests=5, mutation_score=0.9, mutants_total=10,
                diff_status="ok", diff_examples=40, resolved_ratio=1.0, new_issues=0, judge_score=0.9)


# ------------------------------------------------------------------ Evidence і довіра

def test_evidence_roundtrip():
    e = Evidence(tests_ok=True, mutation_score=0.5, skipped=["judge"], diff_status="ok", diff_examples=7)
    assert Evidence.from_dict(e.to_dict()) == e


def test_sigmoid_is_stable_and_symmetric():
    assert sigmoid(0) == 0.5
    assert sigmoid(1000) == pytest.approx(1.0) and sigmoid(-1000) == pytest.approx(0.0)
    assert sigmoid(2.3) + sigmoid(-2.3) == pytest.approx(1.0)


def test_no_evidence_gives_prior_only():
    m = TrustModel()
    assert all(v == 0.0 for v in m.features(Evidence()).values())
    assert m.trust(Evidence()) == pytest.approx(sigmoid(DEFAULT_BIAS))


@pytest.mark.parametrize("e, reason", [
    (Evidence(tests_ok=False), "тести проєкту"),
    (Evidence(tests_ok=True, test_regressions=2), "регресія"),
    (Evidence(safety_ok=False), "характеризаційні"),
    (Evidence(diff_status="mismatch"), "диференційне"),
])
def test_hard_fail_vetoes_even_with_strong_other_evidence(e, reason):
    m = TrustModel()
    strong = Evidence(**{**GOOD.to_dict(), **{k: v for k, v in e.to_dict().items()
                                               if v != Evidence().to_dict()[k]}})
    assert reason in m.hard_fail(strong)
    assert m.trust(strong) == 0.0


def test_hard_fail_absent_for_good_and_for_na():
    m = TrustModel()
    assert m.hard_fail(GOOD) is None
    assert m.hard_fail(Evidence(diff_status="na")) is None  # «немає даних» — не провал
    assert m.hard_fail(Evidence(diff_status="error")) is None


def test_feature_normalisation():
    m = TrustModel()
    assert m.features(Evidence(mutation_score=1.0))["mutation"] == 1.0
    assert m.features(Evidence(mutation_score=0.0))["mutation"] == -1.0
    assert m.features(Evidence(mutation_score=0.5))["mutation"] == 0.0
    assert m.features(Evidence(judge_score=0.25))["judge"] == pytest.approx(-0.5)
    f = m.features(Evidence(diff_status="ok", diff_examples=30))
    assert f["differential"] == pytest.approx(math.tanh(1.0))
    assert m.features(Evidence(diff_status="na", diff_examples=30))["differential"] == 0.0
    # «безпечна сітка» без жодного тесту не рахується як доказ
    assert m.features(Evidence(safety_ok=True, safety_tests=0))["safety"] == 0.0
    assert m.features(Evidence(tests_ok=True))["tests"] == 1.0
    assert m.features(Evidence(tests_ok=True, test_regressions=1))["tests"] == 0.0


def test_sonar_feature_penalises_new_issues_and_is_clamped():
    m = TrustModel()
    assert m.features(Evidence(resolved_ratio=1.0))["sonar"] == 1.0
    assert m.features(Evidence(resolved_ratio=1.0, new_issues=1))["sonar"] == pytest.approx(0.5)
    assert m.features(Evidence(resolved_ratio=0.0, new_issues=5))["sonar"] == -1.0


def test_contributions_sum_to_logit():
    m = TrustModel()
    assert m.logit(GOOD) == pytest.approx(m.bias + sum(m.contributions(GOOD).values()))
    assert 0.9 < m.trust(GOOD) < 1.0


@settings(deadline=None, max_examples=60)
@given(a=st.floats(0, 1), b=st.floats(0, 1))
def test_trust_monotone_in_mutation_and_judge(a, b):
    m = TrustModel()
    lo, hi = sorted((a, b))
    base = Evidence(tests_ok=True, diff_status="ok", diff_examples=10)
    for field in ("mutation_score", "judge_score"):
        t_lo = m.trust(Evidence(**{**base.to_dict(), field: lo}))
        t_hi = m.trust(Evidence(**{**base.to_dict(), field: hi}))
        assert t_lo <= t_hi + 1e-12


@settings(deadline=None, max_examples=40)
@given(n1=st.integers(0, 500), n2=st.integers(0, 500))
def test_trust_monotone_in_differential_examples(n1, n2):
    m = TrustModel()
    lo, hi = sorted((n1, n2))
    t = [m.trust(Evidence(tests_ok=True, diff_status="ok", diff_examples=n)) for n in (lo, hi)]
    assert t[0] <= t[1] + 1e-12


def test_calibration_changes_scale_only():
    m = TrustModel()
    flat = m.with_calibration(0.0, 0.0)
    assert flat.trust(GOOD) == pytest.approx(0.5) and flat.trust(Evidence()) == pytest.approx(0.5)
    steep = m.with_calibration(3.0, 0.0)
    assert steep.trust(GOOD) > m.trust(GOOD) > m.trust(Evidence()) > steep.trust(Evidence())
    assert steep.trust(Evidence(tests_ok=False)) == 0.0  # вето не калібрується


# ------------------------------------------------------------------ політика автономності

def test_accept_threshold_grows_with_radius_and_is_capped():
    p = AutonomyPolicy()
    assert p.accept_threshold(0.0) == pytest.approx(0.90)
    assert p.accept_threshold(0.5) == pytest.approx(0.94)
    assert p.accept_threshold(0.0) < p.accept_threshold(0.3) < p.accept_threshold(0.5)
    assert AutonomyPolicy(accept_base=0.99, accept_slope=0.5).accept_threshold(1.0) == 0.999


@pytest.mark.parametrize("trust, radius, hard, expected", [
    (0.95, 0.0, True, Route.REJECT),            # вето сильніше за будь-який T
    (0.10, 0.0, False, Route.REJECT),
    (0.29, 0.0, False, Route.REJECT),
    (0.30, 0.0, False, Route.REVIEW_DEEP),
    (0.64, 0.0, False, Route.REVIEW_DEEP),
    (0.65, 0.0, False, Route.REVIEW_LIGHT),
    (0.89, 0.0, False, Route.REVIEW_LIGHT),
    (0.90, 0.0, False, Route.AUTO_ACCEPT),
    (0.939, 0.5, False, Route.REVIEW_LIGHT),    # поріг при r=0.5 — 0.94
    (0.941, 0.5, False, Route.AUTO_ACCEPT),
    (0.99, 0.51, False, Route.REVIEW_LIGHT),    # за великого радіусу автоприйняття вимкнено
    (0.50, 0.9, False, Route.REVIEW_DEEP),
])
def test_route_table(trust, radius, hard, expected):
    assert AutonomyPolicy().route(trust, radius, hard) is expected


@settings(deadline=None, max_examples=200)
@given(t1=st.floats(0, 1), t2=st.floats(0, 1), r=st.floats(0, 1))
def test_route_monotone_in_trust(t1, t2, r):
    p = AutonomyPolicy()
    lo, hi = sorted((t1, t2))
    assert RANK[p.route(lo, r)] <= RANK[p.route(hi, r)]


@settings(deadline=None, max_examples=200)
@given(t=st.floats(0, 1), r1=st.floats(0, 1), r2=st.floats(0, 1))
def test_route_antitone_in_radius(t, r1, r2):
    p = AutonomyPolicy()
    lo, hi = sorted((r1, r2))
    assert RANK[p.route(t, lo)] >= RANK[p.route(t, hi)]


def test_attention_by_route():
    p = AutonomyPolicy()
    assert p.attention(Route.AUTO_ACCEPT, 40) == 0.0 and p.attention(Route.REJECT, 40) == 0.0
    assert p.attention(Route.REVIEW_DEEP, 40) == 40.0
    assert p.attention(Route.REVIEW_LIGHT, 40) == pytest.approx(12.0)
    assert p.attention(Route.REVIEW_LIGHT, 40) < p.attention(Route.REVIEW_DEEP, 40)


# ------------------------------------------------------------------ калібрування та метрики

def test_auroc_known_values():
    assert auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert auroc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert auroc([1, 1], [0, 1]) == 0.5  # нічия = ½


def test_auroc_needs_both_classes():
    with pytest.raises(ValueError):
        auroc([0.1, 0.2], [1, 1])
    with pytest.raises(ValueError):
        auroc([0.1, 0.2], [0, 0])


@settings(deadline=None, max_examples=60)
@given(st.lists(st.tuples(st.integers(-5, 5), st.booleans()), min_size=4, max_size=40))
def test_auroc_invariances(data):
    scores, labels = [d[0] for d in data], [d[1] for d in data]
    if all(labels) or not any(labels):
        return
    a = auroc(scores, labels)
    assert 0.0 <= a <= 1.0
    assert auroc([2 * s + 1 for s in scores], labels) == pytest.approx(a)       # монотонне перетворення
    assert auroc([-s for s in scores], labels) == pytest.approx(1.0 - a)        # інверсія


def test_brier():
    assert brier([1.0, 0.0], [1, 0]) == 0.0
    assert brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert brier([0.0, 1.0], [1, 0]) == 1.0


def _synthetic(n, a_true, c_true, seed):
    rng = random.Random(seed)
    z = [rng.uniform(-3, 3) for _ in range(n)]
    y = [1 if rng.random() < sigmoid(a_true * v + c_true) else 0 for v in z]
    return z, y


def test_platt_recovers_parameters_and_improves_brier():
    z, y = _synthetic(6000, 2.0, -1.0, seed=1)
    a, c = fit_platt(z, y)
    assert a == pytest.approx(2.0, abs=0.25) and c == pytest.approx(-1.0, abs=0.2)
    before = brier([sigmoid(v) for v in z], y)
    after = brier([sigmoid(a * v + c) for v in z], y)
    assert after < before


def test_platt_identity_on_calibrated_data_and_finite_on_separable():
    z, y = _synthetic(6000, 1.0, 0.0, seed=2)
    a, c = fit_platt(z, y)
    assert a == pytest.approx(1.0, abs=0.2) and c == pytest.approx(0.0, abs=0.2)
    a2, c2 = fit_platt([-2, -1, 1, 2], [0, 0, 1, 1])  # ідеально роздільні: регуляризація тримає параметри скінченними
    assert math.isfinite(a2) and math.isfinite(c2) and a2 > 0


def test_group_folds_partition_and_keep_groups_together():
    groups = ["a", "b", "c", "a", "b", "d", "e", "e", "c", "a"]
    folds = group_folds(groups, 3)
    flat = sorted(i for f in folds for i in f)
    assert flat == list(range(len(groups)))
    for g in set(groups):
        owner = {fi for fi, f in enumerate(folds) for i in f if groups[i] == g}
        assert len(owner) == 1
    assert len(group_folds(groups, 50)) == len(set(groups))  # не більше фолдів, ніж проєктів


def test_cross_val_never_trains_on_test_project(monkeypatch):
    z, y = _synthetic(120, 1.5, -0.5, seed=3)
    groups = [f"p{i % 6}" for i in range(120)]
    seen = []
    real = calib.fit_platt

    def spy(logits, labels, *a, **kw):
        seen.append(len(logits))
        return real(logits, labels, *a, **kw)

    monkeypatch.setattr(calib, "fit_platt", spy)
    out = cross_val_calibrated(z, y, groups, k=3)
    assert len(out) == 120 and all(0.0 < p < 1.0 for p in out)
    assert len(seen) == 3 and all(n < 120 for n in seen)       # кожне калібрування — без проєктів тестового фолда
    assert sum(120 - n for n in seen) == 120                   # а кожен приклад побував у тесті рівно один раз

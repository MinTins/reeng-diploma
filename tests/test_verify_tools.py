"""Тести інструментів верифікації: pytest-раннер, мутаційний бекенд, диференційне тестування."""

import ast
import textwrap

import pytest

from reeng.differential import run_differential, split_symbol
from reeng.models import Region
from reeng.mutation import AstMutationBackend, generate_mutants
from reeng.sandbox import replace_lines
from reeng.testrun import regressions, run_pytest

CALC = """
    def clamp(x, lo, hi):
        if x < lo:
            return lo
        if x > hi:
            return hi
        return x

    def other(a, b):
        return a + b
"""
STRONG = """
    from pkg.calc import clamp

    def test_clamp():
        assert clamp(5, 0, 10) == 5
        assert clamp(-1, 0, 10) == 0
        assert clamp(11, 0, 10) == 10
        assert clamp(0, 0, 10) == 0
        assert clamp(10, 0, 10) == 10
"""
WEAK = """
    from pkg.calc import clamp

    def test_clamp():
        assert clamp(5, 0, 10) == 5
"""


# ---------------------------------------------------------------- pytest-раннер

def test_run_pytest_pass_fail_and_regressions(mini):
    root = mini({"src/pkg/__init__.py": "", "src/pkg/calc.py": CALC, "tests/test_calc.py": STRONG})
    ok = run_pytest(root)
    assert ok.ok and ok.passed == 1 and not ok.failed_ids
    (root / "src/pkg/calc.py").write_text(textwrap.dedent(CALC).replace("return lo", "return hi"))
    bad = run_pytest(root)
    assert not bad.ok and bad.failed == 1
    assert regressions(ok, bad) == ok.passed_ids


def test_run_pytest_no_tests_and_timeout(mini):
    root = mini({"src/pkg/__init__.py": ""})
    r = run_pytest(root)
    assert r.no_tests and r.ok
    slow = mini({"tests/test_slow.py": "import time\ndef test_x():\n    time.sleep(5)\n"}, name="slow")
    t = run_pytest(slow, timeout=1)
    assert t.timed_out and not t.ok


# ---------------------------------------------------------------- мутації

def test_mutants_are_limited_to_region_and_valid():
    src = textwrap.dedent(CALC)
    lines = src.splitlines()
    start = next(i for i, ln in enumerate(lines, 1) if ln.startswith("def clamp"))
    end = next(i for i, ln in enumerate(lines, 1) if ln.startswith("def other")) - 2
    muts = generate_mutants(src, start, end, max_mutants=100)
    assert muts and {"compare", "negate-condition", "return-none"} <= {m.operator for m in muts}
    for m in muts:
        ast.parse(m.source)
        assert m.source != ast.unparse(ast.parse(src)) + "\n"
        assert "a + b" in m.source and "a - b" not in m.source  # other() не мутується
    assert generate_mutants(src, 1000, 1010) == []


def test_mutants_are_deterministic_and_capped():
    src = textwrap.dedent(CALC)
    a = generate_mutants(src, 1, 8, max_mutants=5, seed=3)
    b = generate_mutants(src, 1, 8, max_mutants=5, seed=3)
    assert len(a) == 5 and [m.source for m in a] == [m.source for m in b]


def test_docstrings_and_fstrings_are_not_mutated():
    src = 'def f(x):\n    """doc"""\n    return f"v={x}"\n'
    descs = [m.description for m in generate_mutants(src, 1, 3, max_mutants=50)]
    assert descs == ["return x → return None"]


def test_mutation_score_strong_vs_weak_and_file_restored(mini):
    strong = mini({"src/pkg/__init__.py": "", "src/pkg/calc.py": CALC, "tests/test_calc.py": STRONG}, name="s")
    weak = mini({"src/pkg/__init__.py": "", "src/pkg/calc.py": CALC, "tests/test_calc.py": WEAK}, name="w")
    be = AstMutationBackend(max_mutants=30, timeout=30)
    region = Region("src/pkg/calc.py", 1, 7)
    before = (strong / "src/pkg/calc.py").read_text()
    rs = be.score(strong, region)
    rw = be.score(weak, region)
    assert rs.score is not None and rw.score is not None
    assert rs.score > rw.score
    assert rw.survived > 0 and rw.survivors
    assert (strong / "src/pkg/calc.py").read_text() == before


def test_mutation_baseline_failure_gives_no_score(mini):
    root = mini({"src/pkg/__init__.py": "", "src/pkg/calc.py": CALC,
                 "tests/test_calc.py": "def test_bad():\n    assert False\n"})
    r = AstMutationBackend(max_mutants=5, timeout=20).score(root, Region("src/pkg/calc.py", 1, 7))
    assert r.score is None and not r.baseline_ok


# ---------------------------------------------------------------- диференційне тестування

def _two_trees(mini, old_src, new_src):
    old = mini({"src/pkg/__init__.py": "", "src/pkg/m.py": old_src}, name="old")
    new = mini({"src/pkg/__init__.py": "", "src/pkg/m.py": new_src}, name="new")
    return old, new


OLD_DISCOUNT = """
    def rate(qty: int, vip: bool) -> float:
        if qty >= 10:
            return 0.2 if vip else 0.1
        return 0.0
"""


def test_differential_equivalent_refactoring_is_ok(mini):
    new = """
        def rate(qty: int, vip: bool) -> float:
            base = 0.1 if qty >= 10 else 0.0
            return base * 2 if (vip and qty >= 10) else base
    """
    old_root, new_root = _two_trees(mini, OLD_DISCOUNT, new)
    d = run_differential(old_root, new_root, "pkg.m", "rate", examples=60)
    assert d.status == "ok" and d.examples > 0


def test_differential_finds_boundary_error_found_via_constants(mini):
    new = OLD_DISCOUNT.replace("qty >= 10", "qty > 10")
    old_root, new_root = _two_trees(mini, OLD_DISCOUNT, new)
    d = run_differential(old_root, new_root, "pkg.m", "rate", examples=60)
    assert d.status == "mismatch" and d.mismatch_count >= 1 and d.mismatches[0]["args"].startswith("(10,")


def test_differential_compares_exceptions_and_argument_mutation(mini):
    old = """
        def div(a: int, b: int) -> float:
            return a / b

        def prep(xs: list[int]) -> list[int]:
            xs.sort()
            return xs
    """
    new = """
        def div(a: int, b: int) -> float:
            return a / b if b else 0.0

        def prep(xs: list[int]) -> list[int]:
            return sorted(xs)
    """
    o, n = _two_trees(mini, old, new)
    assert run_differential(o, n, "pkg.m", "div", examples=40).status == "mismatch"  # виняток зник
    assert run_differential(o, n, "pkg.m", "prep", examples=40).status == "mismatch"  # аргумент більше не мутує


def test_differential_not_applicable_cases(mini):
    old = """
        import random

        def noannot(a, b):
            return a + b

        def rnd(a: int) -> float:
            return random.random() + a

        def varargs(*a: int) -> int:
            return sum(a)

        class K:
            def m(self, a: int) -> int:
                return a
    """
    o, n = _two_trees(mini, old, old)
    for fn in ("noannot", "rnd", "varargs"):
        d = run_differential(o, n, "pkg.m", fn, examples=10)
        assert d.status == "na", (fn, d)
    assert split_symbol("pkg.m.K.m", "pkg.m") is None  # методи не підтримуються
    assert split_symbol("pkg.m.rnd", "pkg.m") == "rnd"


def test_differential_missing_function_in_new_version(mini):
    old = "def f(a: int) -> int:\n    return a\n"
    new = "def g(a: int) -> int:\n    return a\n"
    o, n = _two_trees(mini, old, new)
    assert run_differential(o, n, "pkg.m", "f", examples=5).status == "error"


def test_replace_lines_roundtrip():
    text = "a\nb\nc\nd\n"
    assert replace_lines(text, 2, 3, "X") == "a\nX\nd\n"
    with pytest.raises(ValueError):
        replace_lines(text, 3, 9, "X")


# ---------------------------------------------------------------- гранична фаза диференційного тестування

def test_boundary_phase_finds_single_point_mismatch_with_few_random_examples(mini):
    old = """
        def band(n: int) -> str:
            return "big" if n >= 100 else "mid"
    """
    new = old.replace(">= 100", "> 100")
    o, n = _two_trees(mini, old, new)
    d = run_differential(o, n, "pkg.m", "band", examples=3)   # випадкові входи майже напевно промахнулися б
    assert d.status == "mismatch" and d.mismatches[0]["args"] == "(100,)"


def test_boundary_cases_cover_single_variations_and_combinations():
    from typing import Literal, Optional

    from reeng._diff_driver import boundary_cases, simple_value, typical_value

    pools = {"ints": [9, 10], "floats": [], "strs": ["UA"]}
    cases = boundary_cases([int, bool, str], pools)
    assert len(cases) == len(set(map(repr, cases)))                       # без дублікатів
    for expected in [(9, False, ""), (10, False, ""), (0, False, "UA"),   # одна змінна на межі, решта «прості»
                     (10, True, "a"), (1, True, "UA"),                    # решта «типові» (ненульові)
                     (10, True, "UA")]:                                   # комбінація
        assert expected in cases, expected
    assert (None,) in boundary_cases([Optional[int]], {"ints": [], "floats": [], "strs": []})
    assert ("a",) in boundary_cases([Literal["a", "b"]], pools) and ("b",) in boundary_cases([Literal["a", "b"]], pools)
    assert boundary_cases([object], pools) == []                          # невідомий тип — без граничної фази
    assert boundary_cases([], pools) == []


def test_boundary_cases_are_capped_without_enumerating_the_product():
    from reeng._diff_driver import boundary_cases

    pools = {"ints": list(range(40)), "floats": [], "strs": []}
    cases = boundary_cases([int] * 8, pools)                              # 41**8 комбінацій не перебираються
    assert len(cases) == 300
    assert boundary_cases([int], pools, limit=7).__len__() == 7


def test_simple_and_typical_values():
    from typing import Optional

    from reeng._diff_driver import simple_value, typical_value

    assert simple_value(list[int]) == [] and simple_value(tuple[int, str]) == (0, "")
    assert simple_value(dict[str, int]) == {} and simple_value(Optional[str]) == ""
    assert typical_value(int) == 1 and typical_value(float) == 1.0 and typical_value(str) == "a"
    assert typical_value(bool) is True and typical_value(list[int]) == []


def test_boundary_phase_needs_nonzero_base_values(mini):
    # рання гілка `price <= 0` ховала б зміну межі, якби решта параметрів завжди були нульовими
    old = """
        def total(price: float, qty: int) -> float:
            if price <= 0:
                return 0.0
            return price * qty * (0.9 if qty >= 10 else 1.0)
    """
    o, n = _two_trees(mini, old, old.replace("qty >= 10", "qty > 10"))
    assert run_differential(o, n, "pkg.m", "total", examples=2).status == "mismatch"

"""Тести клієнта LLM та агентів (Виконавець змін, Генератор тестів, Суддя)."""

import json
import textwrap

import pytest

from conftest import http_server
from reeng.agents import (
    Executor,
    Judge,
    PatchRejected,
    TestGenerator,
    build_patch,
    drop_tests,
    extract_code,
)
from reeng.llm import LLMError, OpenAICompatModel, ScriptedModel
from reeng.models import Candidate, Issue
from reeng.mutation import AstMutationBackend


def cand(file="src/pkg/calc.py", symbol="pkg.calc.clamp", start=1, end=6, cid="clamp", issues=None):
    return Candidate(id=cid, file=file, symbol=symbol, start=start, end=end, issues=issues or [],
                     benefit=10.0, prior_risk=0.2, cost=1.0, attention=5.0, radius=0.0)


def fenced(code: str, lang="python") -> str:
    return f"Ось результат:\n```{lang}\n{textwrap.dedent(code).strip()}\n```\nГотово."


# ------------------------------------------------------------------ клієнт LLM

def test_openai_compat_request_shape_usage_and_auth():
    def handler(method, path, headers, body):
        return 200, {"choices": [{"message": {"content": "відповідь"}}],
                     "usage": {"prompt_tokens": 11, "completion_tokens": 4}}

    with http_server(handler) as (url, log):
        m = OpenAICompatModel("m-1", base_url=url + "/v1/", api_key="sekret", seed=7, max_tokens=50)
        assert m.complete("SYS", "USR") == "відповідь"
        m.complete("SYS", "USR")
    req = log[0]
    assert req["method"] == "POST" and req["path"] == "/v1/chat/completions"
    assert req["headers"]["Authorization"] == "Bearer sekret"
    body = json.loads(req["body"])
    assert body["model"] == "m-1" and body["temperature"] == 0.0 and body["seed"] == 7 and body["max_tokens"] == 50
    assert body["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USR"}]
    assert (m.usage.calls, m.usage.prompt_tokens, m.usage.completion_tokens, m.usage.total_tokens) == (2, 22, 8, 30)


def test_openai_compat_optional_fields_absent_by_default():
    with http_server(lambda *a: (200, {"choices": [{"message": {"content": "x"}}]})) as (url, log):
        OpenAICompatModel("m", base_url=url, seed=None).complete("s", "u")
    assert "Authorization" not in log[0]["headers"]
    body = json.loads(log[0]["body"])
    assert "seed" not in body and "max_tokens" not in body


def test_openai_compat_errors_become_llm_error():
    with http_server(lambda *a: (500, {"error": "boom"})) as (url, _):
        with pytest.raises(LLMError, match="не вдався"):
            OpenAICompatModel("m", base_url=url, timeout=5).complete("s", "u")
    with http_server(lambda *a: (200, {"unexpected": True})) as (url, _):
        with pytest.raises(LLMError, match="неочікувана"):
            OpenAICompatModel("m", base_url=url, timeout=5).complete("s", "u")
    with pytest.raises(LLMError):  # ніхто не слухає порт
        OpenAICompatModel("m", base_url="http://127.0.0.1:9", timeout=2).complete("s", "u")


def test_scripted_model_list_and_callable():
    m = ScriptedModel("s", ["a", "b"])
    assert [m.complete("", ""), m.complete("", ""), m.complete("", "")] == ["a", "b", "b"]
    assert len(m.calls) == 3
    f = ScriptedModel("f", lambda system, user: user.upper())
    assert f.complete("sys", "abc") == "ABC"


# ------------------------------------------------------------------ розбір відповіді

def test_extract_code_variants():
    assert extract_code("```python\nx = 1\n```") == "x = 1\n"
    assert extract_code("текст\n```\ny = 2\n```\nще\n```python\nz = 3\n```") == "y = 2\n"  # перший блок
    assert extract_code("```py\nq = 4\n```") == "q = 4\n"
    assert extract_code("жодного блоку") is None
    assert extract_code("```python\nне закритий блок") is None


# ------------------------------------------------------------------ build_patch

OLD = textwrap.dedent('''\
    import os


    def f(a, b=2):
        if a > 0:
            if b > 0:
                return a + b
        return 0


    def g():
        return 1
''')


def test_build_patch_replaces_only_the_region():
    c = cand(file="m.py", symbol="m.f", start=4, end=8, cid="f")
    reply = fenced("""
        def f(a, b=2):
            return a + b if a > 0 and b > 0 else 0
    """)
    p = build_patch(OLD, c, reply)
    assert p.new_text.startswith("import os\n\n\ndef f(a, b=2):\n    return a + b if a > 0 and b > 0 else 0\n\n\ndef g():")
    assert p.new_text.endswith("def g():\n    return 1\n")
    assert (p.start, p.end, p.new_end) == (4, 8, 5)
    assert p.diff_lines == 5  # 4 видалені + 1 додано (сигнатура — контекст)
    assert "--- a/m.py" in p.diff and "+++ b/m.py" in p.diff


def test_build_patch_adds_indent_for_methods():
    old = textwrap.dedent('''\
        class K:
            def m(self, x):
                if x:
                    return 1
                return 0

            def n(self):
                return 2
    ''')
    c = cand(file="m.py", symbol="m.K.m", start=2, end=5, cid="m")
    p = build_patch(old, c, fenced("""
        def m(self, x):
            return 1 if x else 0
    """))
    assert "    def m(self, x):\n        return 1 if x else 0\n\n    def n(self):" in p.new_text
    compile(p.new_text, "m.py", "exec")


def test_build_patch_allows_annotations_but_not_interface_changes():
    c = cand(file="m.py", symbol="m.f", start=4, end=8, cid="f")
    ok = build_patch(OLD, c, fenced("""
        def f(a: int, b: int = 2) -> int:
            return a + b if a > 0 and b > 0 else 0
    """))
    assert "-> int" in ok.new_text
    for bad_def in ("def f(a, c=2):", "def f(a, b=3):", "def f(a):", "def f(a, b=2, *args):", "def f(a, *, b=2):"):
        with pytest.raises(PatchRejected, match="параметри"):
            build_patch(OLD, c, fenced(f"{bad_def}\n    return 0"))


@pytest.mark.parametrize("reply, fragment", [
    ("лише слова без коду", "немає блоку коду"),
    (fenced("def f(a, b=2:\n    return"), "коректного"),               # синтаксична помилка
    (fenced("def other(a, b=2):\n    return 0"), "немає (коректного) визначення"),
    (fenced("x = 1"), "немає (коректного) визначення"),
])
def test_build_patch_rejects_malformed_replies(reply, fragment):
    c = cand(file="m.py", symbol="m.f", start=4, end=8, cid="f")
    with pytest.raises(PatchRejected, match=fragment.replace("(", r"\(").replace(")", r"\)")):
        build_patch(OLD, c, reply)


def test_build_patch_decorated_function():
    old = textwrap.dedent('''\
        import functools


        @functools.lru_cache
        def sq(x):
            y = x * x
            return y
    ''')
    c = cand(file="m.py", symbol="m.sq", start=4, end=7, cid="sq")
    p = build_patch(old, c, fenced("""
        @functools.lru_cache
        def sq(x):
            return x * x
    """))
    assert p.new_text.count("@functools.lru_cache") == 1 and p.new_text.rstrip().endswith("return x * x")


def test_build_patch_rejects_broken_whole_file():
    old = "def f(a):\n    return a\n"
    c = cand(file="m.py", symbol="m.f", start=1, end=2, cid="f")
    # блок сам по собі синтаксично коректний, але зі зміщеним відступом ламає файл, якщо вставити його в тіло
    with pytest.raises(PatchRejected):
        build_patch(old, c, fenced("def f(a):\n    return a\n  x = (\n"))


# ------------------------------------------------------------------ Виконавець

def test_executor_prompt_and_propose(mini):
    root = mini({"src/pkg/__init__.py": "", "src/pkg/calc.py": """
        def clamp(x, lo, hi):
            if x < lo:
                return lo
            if x > hi:
                return hi
            return x
    """})
    c = cand(issues=[Issue("K1", "S3776", "src/pkg/calc.py", 2, "занадто складна", 5.0)])
    model = ScriptedModel("exec", [fenced("""
        def clamp(x, lo, hi):
            return min(max(x, lo), hi)
    """)])
    ex = Executor(model)
    patch = ex.propose(root, c)
    system, user = model.calls[0]
    assert "behavior-preserving" in system and "ONE fenced" in system
    assert "[S3776] line 2: занадто складна" in user and "def clamp(x, lo, hi):" in user and "lines 1-6" in user
    assert "min(max(x, lo), hi)" in patch.new_text
    assert "if x < lo" in (root / "src/pkg/calc.py").read_text()  # Виконавець нічого не записує сам


# ------------------------------------------------------------------ Генератор тестів

CALC = """
    def clamp(x, lo, hi):
        if x < lo:
            return lo
        if x > hi:
            return hi
        return x
"""
IMPORT = "from pkg.calc import clamp\n\n"
WEAK = IMPORT + "def test_inside():\n    assert clamp(5, 0, 10) == 5\n"
STRONG = IMPORT + textwrap.dedent("""
    def test_inside():
        assert clamp(5, 0, 10) == 5

    def test_below():
        assert clamp(-1, 0, 10) == 0

    def test_above():
        assert clamp(11, 0, 10) == 10

    def test_low_edge():
        assert clamp(0, 0, 10) == 0

    def test_high_edge():
        assert clamp(10, 0, 10) == 10
""")


@pytest.fixture
def calc_root(mini):
    return mini({"src/pkg/__init__.py": "", "src/pkg/calc.py": CALC})


def _gen(model, rounds=0, target=0.95, max_mutants=8):
    return TestGenerator(model, AstMutationBackend(max_mutants=max_mutants, timeout=30), rounds=rounds,
                         target_score=target, timeout=60)


def test_testgen_returns_safety_net_without_touching_workdir(calc_root):
    net = _gen(ScriptedModel("tg", [fenced(STRONG)])).generate(calc_root, cand())
    assert net is not None and net.n_tests == 5 and net.rounds == 0
    assert net.rel_path == "tests/test_reeng_clamp.py" and "def test_below" in net.code
    assert net.mutation_score is not None and net.mutation_score >= 0.7
    assert not (calc_root / "tests").exists()


def test_testgen_drops_tests_that_do_not_pin_current_behaviour(calc_root):
    wrong = STRONG + "\ndef test_wrong():\n    assert clamp(5, 0, 10) == 6\n"
    net = _gen(ScriptedModel("tg", [fenced(wrong)])).generate(calc_root, cand())
    assert net is not None and net.n_tests == 5 and "test_wrong" not in net.code
    assert any("test_wrong" in n for n in net.notes)


def test_testgen_gives_up_when_nothing_usable(calc_root):
    assert _gen(ScriptedModel("tg", ["вибачте, не можу"])).generate(calc_root, cand()) is None
    only_wrong = IMPORT + "def test_wrong():\n    assert clamp(5, 0, 10) == 6\n"
    assert _gen(ScriptedModel("tg", [fenced(only_wrong)])).generate(calc_root, cand()) is None
    assert _gen(ScriptedModel("tg", [fenced("x = 1")])).generate(calc_root, cand()) is None  # без test_*


def test_testgen_second_round_uses_survivors_and_improves(calc_root):
    first = _gen(ScriptedModel("tg", [fenced(WEAK)]), rounds=0).generate(calc_root, cand())
    model = ScriptedModel("tg", [fenced(WEAK), fenced(STRONG)])
    second = _gen(model, rounds=1).generate(calc_root, cand())
    assert first is not None and second is not None
    assert second.rounds == 1 and second.n_tests == 5
    assert second.mutation_score > first.mutation_score
    assert len(model.calls) == 2
    prompt2 = model.calls[1][1]
    assert "NOT detected" in prompt2 and "Current tests" in prompt2 and "- line" in prompt2


def test_testgen_stops_early_when_target_reached(calc_root):
    model = ScriptedModel("tg", [fenced(STRONG), fenced(WEAK)])
    net = _gen(model, rounds=3, target=0.0).generate(calc_root, cand())
    assert net is not None and net.rounds == 0 and len(model.calls) == 1


def test_drop_tests_keeps_other_definitions():
    code = "import os\n\ndef helper():\n    return 1\n\ndef test_a():\n    assert helper()\n\ndef test_b():\n    assert False\n"
    out = drop_tests(code, {"test_b"})
    assert "test_a" in out and "helper" in out and "test_b" not in out


# ------------------------------------------------------------------ Суддя

@pytest.mark.parametrize("reply, expected", [
    ("SCORE: 0.85\nREASON: еквівалентно", 0.85),
    ("SCORE: 1\nREASON: ok", 1.0),
    ("SCORE: 0\nREASON: ні", 0.0),
    ("міркування...\nSCORE: 0.3", 0.3),
    ("SCORE: 1.5", 1.0),
    ("немає оцінки", None),
    ("SCORE: висока", None),
])
def test_judge_parses_score(reply, expected):
    j = Judge(ScriptedModel("j", [reply]))
    assert j.score(cand(), "--- a/x\n+++ b/x\n") == expected


def test_judge_prompt_contains_symbol_and_diff():
    model = ScriptedModel("j", ["SCORE: 0.5"])
    Judge(model).score(cand(symbol="pkg.calc.clamp"), "-old line\n+new line\n")
    system, user = model.calls[0]
    assert "independent code reviewer" in system and "SCORE:" in system
    assert "pkg.calc.clamp" in user and "+new line" in user

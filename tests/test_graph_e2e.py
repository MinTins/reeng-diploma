"""Наскрізні тести оркестратора: повний цикл, зупинка/відновлення, відмови, помилки запуску."""

import json
import textwrap
from pathlib import Path

import pytest

from conftest import TOY
from reeng.agents import Executor
from reeng.autonomy import AutonomyPolicy
from reeng.demo import run_demo
from reeng.graph import Services, relocate, resume_campaign, run_campaign
from reeng.llm import ScriptedModel
from reeng.models import Candidate, Issue
from reeng.mutation import AstMutationBackend
from reeng.planner import Budget
from reeng.quality import ProxyQualityProvider
from reeng.review import FileReviewChannel
from reeng.sandbox import git

CORE = """
    def classify(n: int, flag: bool) -> str:
        if n < 0:
            return "neg"
        if n == 0:
            return "zero"
        if n < 10:
            if flag:
                return "small-flag"
            return "small"
        if n < 100:
            return "mid"
        return "big"
"""
CORE_TESTS = """
    from shop2.core import classify

    def test_some():
        assert classify(-1, False) == "neg"
        assert classify(5, False) == "small"
        assert classify(50, True) == "mid"
"""
REFACTORED = '''```python
_BOUNDS = (0, 1, 10, 100)
_NAMES = ("neg", "zero", "small", "mid", "big")


def classify(n: int, flag: bool) -> str:
    name = _NAMES[bisect.bisect_right(_BOUNDS, n)]
    return name + "-flag" if flag and name == "small" else name
```'''
REFACTORED_WITH_IMPORT = REFACTORED.replace("_BOUNDS = (0", "import bisect\n\n_BOUNDS = (0", 1)


def mini_repo(mini, core=CORE, tests=CORE_TESTS):
    return mini({"src/shop2/__init__.py": "", "src/shop2/core.py": core, "tests/test_core.py": tests}, name="shop2")


def services(tmp_path: Path, executor_reply: str = REFACTORED_WITH_IMPORT, **kw) -> Services:
    # автоприйняття вимкнено порогом 0.999 — кожна не відхилена зміна йде до людини
    base = dict(
        executor=Executor(ScriptedModel("exec", [executor_reply])), testgen=None, judge=None,
        review=FileReviewChannel(tmp_path / "reviews"), quality=ProxyQualityProvider(threshold=3),
        mutation=AstMutationBackend(max_mutants=8, timeout=30),
        policy=AutonomyPolicy(accept_base=0.999, accept_slope=0.0),
        budget=Budget(cost=20.0, attention=200.0, risk=6.0), diff_examples=20, test_timeout=60,
    )
    base.update(kw)
    return Services(**base)


def snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts and ".git" not in p.parts}


# ------------------------------------------------------------------ relocate

def _cand(symbol, file, start, end, issues=()):
    return Candidate("c", file, symbol, start, end, list(issues), 1, 0.1, 1, 5, 0.0)


def test_relocate_follows_function_after_lines_shift(tmp_path):
    f = tmp_path / "src/pkg/m.py"
    f.parent.mkdir(parents=True)
    f.write_text("def a():\n    return 1\n\n\ndef b(x):\n    if x:\n        return 2\n    return 3\n")
    c = _cand("pkg.m.b", "src/pkg/m.py", 5, 8, [Issue("k", "r", "src/pkg/m.py", 6, "m", 5.0, 7)])
    f.write_text("import os\n\n\ndef a():\n    x = 1\n    return x\n\n\n" + f.read_text().split("\n\n\n", 1)[1])
    moved = relocate(tmp_path, c)
    assert moved is not None and (moved.start, moved.end) == (9, 12)
    assert (moved.issues[0].line, moved.issues[0].end_line) == (10, 11)
    assert c.start == 5                                    # вихідний кандидат не змінено


def test_relocate_methods_decorators_and_misses(tmp_path):
    f = tmp_path / "src/pkg/m.py"
    f.parent.mkdir(parents=True)
    f.write_text(textwrap.dedent('''\
        class K:
            @staticmethod
            def s(x):
                return x

            def m(self):
                return 1
    '''))
    s = relocate(tmp_path, _cand("pkg.m.K.s", "src/pkg/m.py", 1, 1))
    assert s is not None and (s.start, s.end) == (2, 4)          # початок — рядок декоратора
    assert relocate(tmp_path, _cand("pkg.m.K.m", "src/pkg/m.py", 1, 1)).start == 6
    assert relocate(tmp_path, _cand("pkg.m.K.zzz", "src/pkg/m.py", 1, 1)) is None
    assert relocate(tmp_path, _cand("pkg.m.Other.m", "src/pkg/m.py", 1, 1)) is None
    assert relocate(tmp_path, _cand("other.mod.f", "src/pkg/m.py", 1, 1)) is None   # символ не з цього модуля
    assert relocate(tmp_path, _cand("pkg.x.f", "src/pkg/x.py", 1, 1)) is None       # файлу немає
    f.write_text("def broken(:\n")
    assert relocate(tmp_path, _cand("pkg.m.broken", "src/pkg/m.py", 1, 1)) is None


# ------------------------------------------------------------------ помилки запуску

def test_campaign_refuses_project_with_failing_or_missing_tests(mini, tmp_path):
    failing = mini({"src/shop2/__init__.py": "", "src/shop2/core.py": CORE,
                    "tests/test_core.py": "def test_x():\n    assert False\n"}, name="bad")
    res = run_campaign(failing, tmp_path / "o1" / "run", services(tmp_path / "o1"), wait=False)
    assert res["status"] == "error" and "не проходять" in res["summary"]["error"]
    empty = mini({"src/shop2/__init__.py": "", "src/shop2/core.py": CORE}, name="empty")
    res = run_campaign(empty, tmp_path / "o2" / "run", services(tmp_path / "o2"), wait=False)
    assert res["status"] == "error" and "немає тестів" in res["summary"]["error"]


# ------------------------------------------------------------------ людина: згода, відмова, очікування

def _first_stop(mini, tmp_path, reply=REFACTORED_WITH_IMPORT, **kw):
    repo = mini_repo(mini)
    svc = services(tmp_path, reply, **kw)
    res = run_campaign(repo, tmp_path / "run", svc, wait=False)
    return repo, res


def test_human_merge_accepts_and_commits(mini, tmp_path):
    repo, first = _first_stop(mini, tmp_path)
    original = snapshot(repo)
    assert first["status"] == "awaiting_review"
    info = first["pending"]
    assert info["route"] in ("review_light", "review_deep") and info["symbol"] == "shop2.core.classify"
    review_md = (tmp_path / "reviews" / f"{info['handle']}.md").read_text(encoding="utf-8")
    assert "Індекс довіри" in review_md and "bisect" in review_md

    # поки вердикту немає — повторне відновлення знову чекає, і нічого не змінюється
    again = resume_campaign(tmp_path / "run", services(tmp_path), wait=False)
    assert again["status"] == "awaiting_review" and again["pending"]["handle"] == info["handle"]
    work = tmp_path / "run" / "work"
    assert "bisect" not in (work / "src/shop2/core.py").read_text()

    (tmp_path / "reviews" / f"{info['handle']}.verdict").write_text("merge\nок\n", encoding="utf-8")
    done = resume_campaign(tmp_path / "run", services(tmp_path), wait=False)   # новий об'єкт, як після перезапуску
    assert done["status"] == "done"
    s = done["summary"]
    assert (s["accepted"], s["human_reviews"], s["auto_accepted"], s["rejected"]) == (1, 1, 0, 0)
    assert s["debt_after"] < s["debt_before"] and s["human_attention"] > 0
    entry = done["ledger"][0]
    assert entry["decision"] == "accepted" and entry["human"] is True and entry["verdict"] == {"merge": True, "comment": "ок"}
    assert "bisect.bisect_right" in (work / "src/shop2/core.py").read_text()
    log = git(work, "log", "--format=%s").stdout
    assert "reeng: shop2.core.classify" in log
    assert git(work, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() == "reeng/run/main"
    assert "reeng/run/changes/" in git(work, "branch", "--list", "reeng/run/changes/*").stdout
    assert snapshot(repo) == original                                           # вихідний репозиторій не змінено
    report = json.loads((tmp_path / "run" / "report.json").read_text(encoding="utf-8"))
    assert report["summary"]["accepted"] == 1 and report["ledger"][0]["symbol"] == "shop2.core.classify"
    # завершену кампанію можна «відновити» — вона просто повертає підсумок
    assert resume_campaign(tmp_path / "run", services(tmp_path))["status"] == "done"


def test_human_close_rejects_and_keeps_code(mini, tmp_path):
    repo, first = _first_stop(mini, tmp_path)
    handle = first["pending"]["handle"]
    (tmp_path / "reviews" / f"{handle}.verdict").write_text("close\nне подобається\n", encoding="utf-8")
    done = resume_campaign(tmp_path / "run", services(tmp_path), wait=False)
    s = done["summary"]
    assert done["status"] == "done" and (s["accepted"], s["rejected"], s["human_reviews"]) == (0, 1, 1)
    assert s["rejected_by_counterexample"] == 0 and s["human_attention"] > 0       # людина витратила увагу, зміни немає
    work = tmp_path / "run" / "work"
    assert (work / "src/shop2/core.py").read_text() == (repo / "src/shop2/core.py").read_text()
    assert done["ledger"][0]["verdict"]["comment"].strip() == "не подобається"


def test_unusable_executor_reply_is_rejected_without_human(mini, tmp_path):
    repo = mini_repo(mini)
    res = run_campaign(repo, tmp_path / "run", services(tmp_path, "вибачте, не знаю"), wait=False)
    assert res["status"] == "done"
    e = res["ledger"][0]
    assert e["decision"] == "rejected" and e["human"] is False and e["attention"] == 0.0
    assert any("пропозицію відхилено" in r for r in e["reasons"])
    assert not list((tmp_path / "reviews").glob("*.md"))


def test_behaviour_change_is_rejected_by_counterexample_without_human(mini, tmp_path):
    wrong = REFACTORED_WITH_IMPORT.replace("(0, 1, 10, 100)", "(0, 1, 10, 101)")   # межа 100 → 101
    repo = mini_repo(mini)
    res = run_campaign(repo, tmp_path / "run", services(tmp_path, wrong), wait=False)
    assert res["status"] == "done"
    e = res["ledger"][0]
    assert e["decision"] == "rejected" and e["human"] is False and e["route"] == "reject" and e["trust"] == 0.0
    assert any("розбіжність" in r for r in e["reasons"])
    assert res["summary"]["rejected_by_counterexample"] == 1 and res["summary"]["human_reviews"] == 0


def test_autonomy_policy_can_accept_without_human(mini, tmp_path):
    repo = mini_repo(mini)
    svc = services(tmp_path, policy=AutonomyPolicy(accept_base=0.5, accept_slope=0.0, max_auto_radius=1.0))
    res = run_campaign(repo, tmp_path / "run", svc, wait=False)
    assert res["status"] == "done"
    e = res["ledger"][0]
    assert e["decision"] == "accepted" and e["human"] is False and e["route"] == "auto_accept"
    assert res["summary"]["auto_accepted"] == 1 and res["summary"]["human_attention"] == 0.0
    assert not list((tmp_path / "reviews").glob("*.md"))


# ------------------------------------------------------------------ демонстрація на toy_shop

@pytest.mark.slow
def test_demo_end_to_end(tmp_path):
    before = snapshot(TOY)
    res = run_demo(TOY, tmp_path / "out")
    assert res["status"] == "done"
    by = {e["symbol"].rsplit(".", 1)[-1]: e for e in res["ledger"]}
    assert set(by) == {"shipping_cost", "apply_discount", "summarize"}

    ship = by["shipping_cost"]
    assert (ship["decision"], ship["route"], ship["human"]) == ("accepted", "auto_accept", False)

    disc = by["apply_discount"]
    assert (disc["decision"], disc["route"], disc["human"], disc["trust"]) == ("rejected", "reject", False, 0.0)
    assert any("розбіжн" in r for r in disc["reasons"])
    assert disc["evidence"]["tests_ok"] is True            # тести проєкту цього не помітили
    assert disc["evidence"]["diff_status"] == "mismatch"

    summ = by["summarize"]
    assert (summ["decision"], summ["route"], summ["human"]) == ("accepted", "review_light", True)
    assert summ["evidence"]["diff_status"] == "na"

    s = res["summary"]
    assert (s["accepted"], s["auto_accepted"], s["human_reviews"], s["rejected"], s["rejected_by_counterexample"]) == (2, 1, 1, 1, 1)
    assert s["debt_after"] < s["debt_before"]
    assert s["llm_usage"] == {}                              # скриптовані моделі не мають лічильників токенів

    work = tmp_path / "out" / "run" / "work"
    pricing = (work / "src/toy_shop/pricing.py").read_text()
    assert "_RATES" in pricing and "qty >= 10" in pricing    # shipping змінено, apply_discount — ні
    assert "sum(prices, 0.0)" in (work / "src/toy_shop/report.py").read_text()
    log = git(work, "log", "--format=%s").stdout
    assert "shipping_cost" in log and "summarize" in log and "apply_discount" not in log
    assert (tmp_path / "out" / "run" / "report.json").exists()
    assert len(list((tmp_path / "out" / "reviews").glob("*.md"))) == 1
    assert snapshot(TOY) == before                           # вихідний іграшковий проєкт не змінено

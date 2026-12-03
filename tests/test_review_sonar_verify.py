"""Тести каналів рев'ю, клієнта Sonar (на імітованому сервері), локального замінника та шару верифікації."""

import base64
import os
import stat
import subprocess
import textwrap
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from conftest import http_server, init_git
from reeng.agents import Judge, Patch, SafetyNet, build_patch
from reeng.llm import ScriptedModel
from reeng.models import Candidate, Issue
from reeng.mutation import AstMutationBackend
from reeng.quality import ProxyQualityProvider
from reeng.review import (
    FileReviewChannel,
    GitHubPRChannel,
    ReviewRequest,
    SimulatedReviewChannel,
    make_change_branch,
    render_review_body,
)
from reeng.sandbox import git
from reeng.sonar import SonarClient, SonarProvider, SonarScanner, parse_effort
from reeng.testrun import run_pytest
from reeng.trust import Evidence, TrustModel
from reeng.verify import compare_issues, verify_change


def make_req(**kw) -> ReviewRequest:
    ev = Evidence(tests_ok=True, safety_ok=True, safety_tests=4, mutation_score=0.75, mutants_total=12,
                  diff_status="ok", diff_examples=40, resolved_ratio=1.0, new_issues=0, judge_score=0.3)
    base = dict(change_id="c1", symbol="pkg.mod.f", route="review_light", trust=0.913, radius=0.25,
                evidence=ev.to_dict(), contributions={"tests": 1.0, "judge": -0.4},
                reasons=["поріг автоприйняття 0.92"], diff="--- a/x\n+++ b/x\n-a\n+b\n", diff_lines=2,
                branch="reeng/r/changes/c1")
    base.update(kw)
    return ReviewRequest(**base)


# ------------------------------------------------------------------ текст запиту на перегляд

def test_render_review_body_contains_key_facts():
    body = render_review_body(make_req())
    assert "## Зміна `pkg.mod.f`" in body
    assert "**Індекс довіри:** 0.91" in body and "радіус впливу:** 0.25" in body and "`review_light`" in body
    assert "| Тести проєкту пройшли | так | регресій: 0 |" in body
    assert "| Мутаційна перевірка ділянки | 0.75 | мутантів: 12 |" in body
    assert "| Диференційне тестування | ok | входів: 40 |" in body
    assert "| Повторний аналіз якості | усунено 100% | нових зауважень: 0 |" in body
    assert "| LLM-суддя (інша модель) | 0.30 |" in body
    assert "tests: +1.00, judge: -0.40" in body and "- поріг автоприйняття 0.92" in body
    assert "```diff\n--- a/x" in body


def test_render_review_body_handles_missing_evidence_and_long_diff():
    req = make_req(evidence=Evidence().to_dict(), reasons=[], diff="\n".join(f"+l{i}" for i in range(250)))
    body = render_review_body(req)
    assert "| Тести проєкту пройшли | — |" in body and "| Мутаційна перевірка ділянки | — |" in body
    assert "(ще 50 рядків)" in body and "+l199" in body and "+l200" not in body
    assert "- —" in body


# ------------------------------------------------------------------ канали

def test_file_channel_roundtrip(tmp_path):
    ch = FileReviewChannel(tmp_path / "reviews")
    h = ch.open(make_req())
    assert h == "c1" and (tmp_path / "reviews/c1.md").exists() and (tmp_path / "reviews/c1.json").exists()
    assert ch.poll(h) is None
    (tmp_path / "reviews/c1.verdict").write_text("MERGE\nвиглядає добре\n", encoding="utf-8")
    v = ch.poll(h)
    assert v.merge is True and v.comment == "виглядає добре"
    (tmp_path / "reviews/c1.verdict").write_text("close", encoding="utf-8")
    assert ch.poll(h).merge is False
    (tmp_path / "reviews/c1.verdict").write_text("", encoding="utf-8")
    assert ch.poll(h).merge is False  # порожній файл — не згода
    assert ch.after_merge(h, tmp_path) is False


def test_simulated_channel_uses_oracle():
    ch = SimulatedReviewChannel(lambda r: r.trust > 0.9)
    a, b = ch.open(make_req(change_id="a", trust=0.95)), ch.open(make_req(change_id="b", trust=0.5))
    assert ch.poll(a).merge is True and ch.poll(b).merge is False
    assert ch.after_merge(a, Path(".")) is False


def _branch_name(root: Path) -> str:
    return git(root, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()


def test_make_change_branch_leaves_base_untouched(tmp_path):
    root = tmp_path / "w"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg/a.py").write_text("x = 1\n")
    init_git(root)
    base = _branch_name(root)
    make_change_branch(root, base, "reeng/r/changes/a", {"pkg/a.py": "x = 2\n", "pkg/new.py": "y = 3\n"}, "зміна a")
    assert _branch_name(root) == base
    assert (root / "pkg/a.py").read_text() == "x = 1\n" and not (root / "pkg/new.py").exists()
    assert git(root, "show", "reeng/r/changes/a:pkg/a.py").stdout == "x = 2\n"
    assert git(root, "log", "-1", "--format=%s", "reeng/r/changes/a").stdout.strip() == "зміна a"


class FakePR:
    def __init__(self, number):
        self.number, self.merged, self.state = number, False, "open"


class FakeRepo:
    def __init__(self):
        self.created, self.prs = [], {}

    def create_pull(self, **kw):
        pr = FakePR(7)
        self.created.append(kw)
        self.prs[7] = pr
        return pr

    def get_pull(self, n):
        return self.prs[n]


class FakeGh:
    def __init__(self):
        self.repo = FakeRepo()
        self.asked = []

    def get_repo(self, name):
        self.asked.append(name)
        return self.repo


@pytest.fixture
def remote_setup(tmp_path):
    """Робоча копія на гілці campaign + «віддалений» bare-репозиторій + гілка зі зміною."""
    work = tmp_path / "work"
    (work / "pkg").mkdir(parents=True)
    (work / "pkg/a.py").write_text("x = 1\n")
    init_git(work)
    git(work, "branch", "-M", "campaign")
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    git(work, "remote", "add", "origin", str(bare))
    git(work, "push", "-q", "origin", "campaign")
    make_change_branch(work, "campaign", "reeng/r/changes/f", {"pkg/a.py": "x = 2\n"}, "зміна f")
    return work, bare


def test_github_channel_open_poll_and_after_merge(remote_setup, tmp_path):
    work, bare = remote_setup
    gh = FakeGh()
    ch = GitHubPRChannel("owner/repo", base="campaign", gh=gh).bind(work)
    handle = ch.open(make_req(branch="reeng/r/changes/f"))
    assert handle == "7" and gh.asked == ["owner/repo"]
    kw = gh.repo.created[0]
    assert kw["head"] == "reeng/r/changes/f" and kw["base"] == "campaign" and "pkg.mod.f" in kw["title"]
    assert "Індекс довіри" in kw["body"]
    assert "reeng/r/changes/f" in git(work, "ls-remote", "--heads", "origin").stdout   # гілку запушено

    assert ch.poll(handle) is None                                   # PR ще відкритий
    gh.repo.prs[7].state = "closed"
    v = ch.poll(handle)
    assert v is not None and v.merge is False                        # закритий без merge
    gh.repo.prs[7].state, gh.repo.prs[7].merged = "closed", True
    assert ch.poll(handle).merge is True

    # «людина» зливає PR на сервері: fast-forward гілки campaign
    human = tmp_path / "human"
    git(tmp_path, "clone", "-q", "-b", "campaign", str(bare), str(human))
    git(human, "fetch", "-q", "origin", "reeng/r/changes/f")
    git(human, "merge", "-q", "--ff-only", "FETCH_HEAD")
    git(human, "push", "-q", "origin", "campaign")

    assert (work / "pkg/a.py").read_text() == "x = 1\n"
    assert ch.after_merge(handle, work) is True
    assert (work / "pkg/a.py").read_text() == "x = 2\n"              # робоча копія синхронізована


def test_github_channel_requires_bind_and_reports_failed_sync(remote_setup):
    work, _ = remote_setup
    ch = GitHubPRChannel("owner/repo", base="campaign", gh=FakeGh())
    with pytest.raises(RuntimeError, match="bind"):
        ch.open(make_req(branch="reeng/r/changes/f"))
    # віддалена гілка розійшлася з локальною: fast-forward неможливий → False, а не виняток
    (work / "pkg/b.py").write_text("z = 0\n")
    git(work, "add", "-A")
    git(work, "commit", "-q", "-m", "локальний коміт")
    other = work.parent / "other"
    git(work.parent, "clone", "-q", "-b", "campaign", str(work.parent / "remote.git"), str(other))
    (other / "pkg/c.py").write_text("w = 0\n")
    git(other, "add", "-A")
    git(other, "commit", "-q", "-m", "чужий коміт")
    git(other, "push", "-q", "origin", "campaign")
    assert GitHubPRChannel("owner/repo", base="campaign", gh=FakeGh()).after_merge("7", work) is False


# ------------------------------------------------------------------ Sonar

@pytest.mark.parametrize("value, minutes", [
    ("45min", 45), ("1h30min", 90), ("2d", 960), ("1d2h5min", 605), ("3h", 180), ("", 0), (None, 0), ("абракадабра", 0),
])
def test_parse_effort(value, minutes):
    assert parse_effort(value) == minutes


def _issue(i, comp="proj:src/pkg/a.py", **kw):
    d = {"key": f"K{i}", "rule": "python:S3776", "component": comp, "line": 10 + i, "message": f"m{i}", "effort": "10min"}
    d.update(kw)
    return d


def test_sonar_search_issues_paginates_maps_fields_and_authenticates():
    pages = {1: [_issue(1), _issue(2, textRange={"startLine": 40, "endLine": 55}, line=None)],
             2: [_issue(3, comp="proj:src/pkg/b.py", effort=None, debt="1h")]}

    def handler(method, path, headers, body):
        q = parse_qs(urlparse(path).query)
        return 200, {"issues": pages[int(q["p"][0])], "paging": {"total": 3, "pageIndex": int(q["p"][0])}}

    with http_server(handler) as (url, log):
        c = SonarClient("tok", "org", "proj", base_url=url + "/")
        issues = c.search_issues(branch="reeng-1", page_size=2)
    assert [i.key for i in issues] == ["K1", "K2", "K3"]
    assert issues[0].file == "src/pkg/a.py" and issues[0].line == 11 and issues[0].effort_min == 10
    assert issues[1].line == 40 and issues[1].end_line == 55
    assert issues[2].file == "src/pkg/b.py" and issues[2].effort_min == 60                 # «debt» як запасне поле
    q = parse_qs(urlparse(log[0]["path"]).query)
    assert urlparse(log[0]["path"]).path == "/api/issues/search"
    assert q["componentKeys"] == ["proj"] and q["organization"] == ["org"] and q["resolved"] == ["false"]
    assert q["branch"] == ["reeng-1"] and q["languages"] == ["py"] and "CODE_SMELL" in q["types"][0]
    assert log[0]["headers"]["Authorization"] == "Basic " + base64.b64encode(b"tok:").decode()
    assert len(log) == 2


def test_sonar_search_issues_empty_and_http_error():
    with http_server(lambda *a: (200, {"issues": [], "paging": {"total": 0}})) as (url, log):
        assert SonarClient("t", "o", "p", base_url=url).search_issues(pull_request="5") == []
    assert parse_qs(urlparse(log[0]["path"]).query)["pullRequest"] == ["5"]
    with http_server(lambda *a: (401, {"errors": [{"msg": "bad token"}]})) as (url, _):
        import requests

        with pytest.raises(requests.HTTPError):
            SonarClient("t", "o", "p", base_url=url).search_issues()


def test_sonar_measures_skips_bad_values():
    payload = {"component": {"measures": [{"metric": "ncloc", "value": "120"}, {"metric": "coverage", "value": "n/a"},
                                          {"metric": "sqale_index", "value": "95.5"}, {"metric": "bugs"}]}}
    with http_server(lambda *a: (200, payload)) as (url, log):
        m = SonarClient("t", "o", "p", base_url=url).measures(branch="b1")
    assert m == {"ncloc": 120.0, "sqale_index": 95.5}
    q = parse_qs(urlparse(log[0]["path"]).query)
    assert q["component"] == ["p"] and q["branch"] == ["b1"] and "sqale_index" in q["metricKeys"][0]


def test_sonar_wait_for_task_outcomes():
    def seq(statuses):
        it = iter(statuses)
        return lambda *a: (200, {"task": {"status": next(it, statuses[-1])}})

    with http_server(seq(["PENDING", "IN_PROGRESS", "SUCCESS"])) as (url, log):
        assert SonarClient("t", "o", "p", base_url=url).wait_for_task("T", timeout=5, poll=0.01) is True
    assert len(log) == 3
    for terminal in ("FAILED", "CANCELED"):
        with http_server(seq([terminal])) as (url, _):
            assert SonarClient("t", "o", "p", base_url=url).wait_for_task("T", timeout=5, poll=0.01) is False
    with http_server(seq(["PENDING"])) as (url, _):
        assert SonarClient("t", "o", "p", base_url=url).wait_for_task("T", timeout=0.1, poll=0.02) is False


def _fake_scanner(tmp_path: Path, exit_code=0, task="TASK-1") -> Path:
    script = tmp_path / "fake-sonar-scanner"
    report = f'mkdir -p .scannerwork && printf "ceTaskId={task}\\nserverUrl=x\\n" > .scannerwork/report-task.txt\n' if task else ""
    script.write_text(f'#!/bin/sh\necho "$@" > "{tmp_path}/args.txt"\n{report}exit {exit_code}\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_sonar_scanner_wrapper(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    client = SonarClient("TOKEN", "my-org", "my-key", base_url="https://sonar.example")
    sc = SonarScanner(client, binary=str(_fake_scanner(tmp_path)), sources="lib", extra=["-Dsonar.python.version=3.12"])
    assert sc.scan(proj, "reeng-abc") == "TASK-1"
    args = (tmp_path / "args.txt").read_text()
    for part in ("-Dsonar.projectKey=my-key", "-Dsonar.organization=my-org", "-Dsonar.host.url=https://sonar.example",
                 "-Dsonar.token=TOKEN", "-Dsonar.sources=lib", "-Dsonar.branch.name=reeng-abc", "-Dsonar.python.version=3.12"):
        assert part in args
    failing = SonarScanner(client, binary=str(_fake_scanner(tmp_path, exit_code=3, task=None)))
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(RuntimeError, match="кодом 3"):
        failing.scan(other, "b")
    clean = SonarScanner(client, binary=str(_fake_scanner(tmp_path, task=None)))
    assert clean.scan(other, "b") is None          # сканер відпрацював, але report-task.txt не створив


class _FakeClient:
    project_key, organization, base_url, token = "p", "o", "https://x", "t"

    def __init__(self, wait_ok=True):
        self.wait_ok, self.branch, self.waited = wait_ok, None, None

    def wait_for_task(self, task, timeout):
        self.waited = (task, timeout)
        return self.wait_ok

    def search_issues(self, **kw):
        self.branch = kw["branch"]
        return [Issue("K", "r", "f.py", 1, "m", 5.0)]


class _FakeScanner:
    def __init__(self, task="T9"):
        self.task, self.branch = task, None

    def scan(self, root, branch):
        self.branch = branch
        return self.task


def test_sonar_provider_scans_waits_and_reads_same_branch(tmp_path):
    client, scanner = _FakeClient(), _FakeScanner()
    issues = SonarProvider(client, scanner, wait_timeout=42).issues(tmp_path)
    assert [i.key for i in issues] == ["K"]
    assert scanner.branch.startswith("reeng-") and client.branch == scanner.branch
    assert client.waited == ("T9", 42)
    with pytest.raises(RuntimeError, match="не завершився"):
        SonarProvider(_FakeClient(wait_ok=False), _FakeScanner()).issues(tmp_path)
    assert SonarProvider(_FakeClient(), _FakeScanner(task=None)).issues(tmp_path)  # без id задачі — не чекаємо


# ------------------------------------------------------------------ локальний замінник якості

def test_proxy_quality_provider_thresholds(toy_copy):
    strict = ProxyQualityProvider(threshold=5).issues(toy_copy)
    lenient = ProxyQualityProvider(threshold=10).issues(toy_copy)
    assert len(strict) > len(lenient) >= 1
    assert all(i.rule == "proxy:cyclomatic-complexity" and i.effort_min > 0 for i in strict)
    assert {i.file for i in lenient} == {"src/toy_shop/pricing.py"}


# ------------------------------------------------------------------ шар верифікації

def _patch(file="src/pkg/calc.py", start=1, end=6, new_end=2, new_text="x\n"):
    return Patch(file, start, end, new_end, "", new_text, "", 0)


def _cand(issues, file="src/pkg/calc.py", start=1, end=6):
    return Candidate("c", file, "pkg.calc.clamp", start, end, issues, 1, 0.1, 1, 5, 0.0)


def _iss(rule, line, file="src/pkg/calc.py"):
    return Issue(f"{rule}{line}", rule, file, line, "m", 5.0)


def test_compare_issues_counts_resolved_and_new_in_region():
    before = [_iss("A", 1), _iss("B", 3)]
    c, p = _cand(before), _patch(start=1, new_end=4)
    assert compare_issues(before, [], c, p) == (1.0, 0)
    assert compare_issues(before, [_iss("A", 2)], c, p) == (0.5, 0)
    assert compare_issues(before, [_iss("A", 2), _iss("B", 3)], c, p) == (0.0, 0)
    assert compare_issues(before, [_iss("C", 2)], c, p) == (1.0, 1)                        # усунуто, але з'явилось нове
    assert compare_issues(before, [_iss("A", 99), _iss("A", 2, file="other.py")], c, p) == (1.0, 0)  # поза ділянкою/файлом
    assert compare_issues([], [_iss("C", 2)], _cand([]), p) == (None, 1)


CALC = """
    def clamp(x: int, lo: int, hi: int) -> int:
        if x < lo:
            return lo
        if x > hi:
            return hi
        return x
"""
TESTS = """
    from pkg.calc import clamp

    def test_clamp():
        assert clamp(5, 0, 10) == 5
        assert clamp(-1, 0, 10) == 0
        assert clamp(11, 0, 10) == 10
"""


@pytest.fixture
def verify_ctx(mini):
    root = mini({"src/pkg/__init__.py": "", "src/pkg/calc.py": CALC, "tests/test_calc.py": TESTS})
    quality = ProxyQualityProvider(threshold=2)
    before = [i for i in quality.issues(root) if i.file == "src/pkg/calc.py"]
    assert before, "для перевірки потрібне зауваження до clamp"
    cand = _cand(before)
    baseline = run_pytest(root)
    assert baseline.ok

    def patch_with(body: str) -> Patch:
        code = f"```python\ndef clamp(x: int, lo: int, hi: int) -> int:\n{textwrap.indent(textwrap.dedent(body).strip(), '    ')}\n```"
        return build_patch((root / "src/pkg/calc.py").read_text(), cand, code)

    def run(patch, safety=None, judge_reply="SCORE: 0.9"):
        judge_model = ScriptedModel("j", [judge_reply])
        ev = verify_change(root, cand, patch, safety, baseline, quality=quality,
                           mutation=AstMutationBackend(max_mutants=6, timeout=30), judge=Judge(judge_model),
                           trust_model=TrustModel(), diff_examples=30, test_timeout=60)
        return ev, judge_model

    return root, patch_with, run


def test_verify_equivalent_refactoring_collects_all_evidence(verify_ctx):
    root, patch_with, run = verify_ctx
    before = (root / "src/pkg/calc.py").read_text()
    ev, judge = run(patch_with("return lo if x < lo else min(x, hi)"))
    assert ev.tests_ok is True and ev.test_regressions == 0
    assert ev.diff_status == "ok" and ev.diff_examples > 0
    assert ev.resolved_ratio == 1.0 and ev.new_issues == 0
    assert ev.mutation_score is not None and ev.mutants_total > 0
    assert ev.judge_score == 0.9 and not ev.skipped and len(judge.calls) == 1
    assert (root / "src/pkg/calc.py").read_text() == before     # вихідний каталог не змінено


def test_verify_stops_at_project_test_failure(verify_ctx):
    _, patch_with, run = verify_ctx
    ev, judge = run(patch_with("return lo"))
    assert ev.tests_ok is False and ev.test_regressions >= 1
    assert ev.skipped == ["safety", "differential", "quality", "mutation", "judge"] and judge.calls == []
    assert TrustModel().trust(ev) == 0.0


def test_verify_differential_catches_what_project_tests_miss(verify_ctx):
    _, patch_with, run = verify_ctx
    # тести проєкту не перевіряють межі: зміна `<` на `<=` проходить їх, але змінює результат лише на межі
    ev, judge = run(patch_with("""
        if x <= lo:
            return lo + 1 if x == lo else lo
        if x > hi:
            return hi
        return x
    """))
    assert ev.tests_ok is True
    assert ev.diff_status == "mismatch"
    assert ev.skipped == ["quality", "mutation", "judge"] and judge.calls == []


def test_verify_safety_net_failure_is_a_veto(verify_ctx):
    _, patch_with, run = verify_ctx
    net = SafetyNet("from pkg.calc import clamp\n\ndef test_edge():\n    assert clamp(0, 0, 10) == 99\n",
                    "tests/test_reeng_clamp.py", 1, 0.5, 0)
    ev, judge = run(patch_with("return lo if x < lo else min(x, hi)"), safety=net)
    assert ev.tests_ok is True and ev.safety_ok is False
    assert ev.skipped == ["differential", "quality", "mutation", "judge"] and judge.calls == []


def test_verify_safety_net_passing_counts_tests(verify_ctx):
    _, patch_with, run = verify_ctx
    net = SafetyNet("from pkg.calc import clamp\n\ndef test_edge():\n    assert clamp(0, 0, 10) == 0\n\n"
                    "def test_top():\n    assert clamp(10, 0, 10) == 10\n", "tests/test_reeng_clamp.py", 2, 0.5, 0)
    ev, _ = run(patch_with("return lo if x < lo else min(x, hi)"), safety=net)
    assert ev.safety_ok is True and ev.safety_tests == 2 and not ev.skipped


def test_verify_differential_finds_subtle_non_equivalence(verify_ctx):
    _, patch_with, run = verify_ctx
    # «очевидний» рефакторинг min(max(x, lo), hi) еквівалентний лише коли lo <= hi; тести проєкту цього не бачать
    ev, judge = run(patch_with("return min(max(x, lo), hi)"))
    assert ev.tests_ok is True and ev.diff_status == "mismatch"
    assert ev.skipped == ["quality", "mutation", "judge"] and judge.calls == []

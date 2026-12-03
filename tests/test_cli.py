"""Тести командного рядка та складання сервісів із конфігурації."""

import importlib.util
import json
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest

from conftest import http_server
from reeng.cli import _print_result, main, services_from_config
from reeng.review import FileReviewChannel, GitHubPRChannel
from reeng.sonar import SonarProvider

BASE_CFG = {"executor": {"model": "exec-model", "base_url": "http://127.0.0.1:1/v1"}}


# ------------------------------------------------------------------ services_from_config

def test_defaults_from_minimal_config(tmp_path):
    svc = services_from_config(BASE_CFG, tmp_path)
    assert svc.executor.model.name == "exec-model" and svc.judge is None
    assert svc.testgen.model is svc.executor.model                         # без [testgen] — та сама модель
    assert isinstance(svc.review, FileReviewChannel) and svc.review.dir == tmp_path / "reviews"
    assert svc.quality.threshold == 10 and svc.budget.cost == 20.0 and svc.kind == "refactor"


def test_overrides_from_config(tmp_path):
    cfg = {
        **BASE_CFG, "kind": "modernize", "diff_examples": 7,
        "testgen": {"model": "tg-model"}, "judge": {"model": "judge-model", "seed": 3},
        "quality": {"provider": "proxy", "threshold": 4},
        "policy": {"accept_base": 0.97}, "budget": {"cost": 5, "attention": 50, "risk": 2},
        "mutation": {"max_mutants": 9, "timeout": 11}, "review": {"dir": "pr"},
    }
    svc = services_from_config(cfg, tmp_path)
    assert svc.testgen.model.name == "tg-model" and svc.judge.model.name == "judge-model" and svc.judge.model.seed == 3
    assert svc.quality.threshold == 4 and svc.policy.accept_base == 0.97 and svc.kind == "modernize"
    assert (svc.budget.cost, svc.budget.attention, svc.budget.risk) == (5, 50, 2) and svc.diff_examples == 7
    assert svc.mutation.max_mutants == 9 and svc.mutation.timeout == 11 and svc.review.dir == tmp_path / "pr"


def test_judge_must_differ_from_executor(tmp_path):
    with pytest.raises(SystemExit, match="іншою моделлю"):
        services_from_config({**BASE_CFG, "judge": {"model": "exec-model"}}, tmp_path)


def test_api_key_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_KEY", "k-123")
    svc = services_from_config({"executor": {"model": "m", "api_key_env": "MY_KEY"}}, tmp_path)
    assert svc.executor.model.api_key == "k-123"
    assert services_from_config({"executor": {"model": "m", "api_key": "inline"}}, tmp_path).executor.model.api_key == "inline"


def test_sonar_and_github_from_config(tmp_path, monkeypatch):
    monkeypatch.setenv("SONAR_TOKEN", "s-token")
    monkeypatch.setenv("GITHUB_TOKEN", "g-token")
    cfg = {**BASE_CFG,
           "quality": {"provider": "sonar"}, "sonar": {"organization": "org", "project_key": "key", "sources": "lib"},
           "review": {"channel": "github", "repo": "me/fork", "base": "campaign"}}
    svc = services_from_config(cfg, tmp_path)
    assert isinstance(svc.quality, SonarProvider)
    assert (svc.quality.client.token, svc.quality.client.organization, svc.quality.client.project_key) == ("s-token", "org", "key")
    assert svc.quality.scanner.sources == "lib" and svc.quality.client.base_url == "https://sonarcloud.io"
    assert isinstance(svc.review, GitHubPRChannel)
    assert (svc.review.repo_full_name, svc.review.token, svc.review.base) == ("me/fork", "g-token", "campaign")


# ------------------------------------------------------------------ друк результату

def test_print_result_variants(capsys):
    _print_result({"status": "awaiting_review", "pending": {"handle": "h1"}})
    assert "awaiting_review" in capsys.readouterr().out
    _print_result({"status": "error", "summary": {"error": "немає тестів"}})
    assert "помилка: немає тестів" in capsys.readouterr().out
    entry = {"symbol": "pkg.f", "trust": None, "route": "reject", "decision": "rejected", "human": False,
             "reasons": ["розбіжність"]}
    _print_result({"status": "done", "ledger": [entry], "summary": {
        "debt_before": 30, "debt_after": 30, "accepted": 0, "changes_planned": 1, "human_reviews": 0, "human_attention": 0.0}})
    out = capsys.readouterr().out
    assert "pkg.f" in out and "T=—" in out and "· розбіжність" in out and "прийнято 0 з 1" in out


# ------------------------------------------------------------------ run / resume з «справжнім» HTTP-клієнтом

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
TESTS = """
    from shop2.core import classify

    def test_some():
        assert classify(-1, False) == "neg"
        assert classify(5, False) == "small"
"""
REPLY = """```python
import bisect

_BOUNDS = (0, 1, 10, 100)
_NAMES = ("neg", "zero", "small", "mid", "big")


def classify(n: int, flag: bool) -> str:
    name = _NAMES[bisect.bisect_right(_BOUNDS, n)]
    return name + "-flag" if flag and name == "small" else name
```"""


def test_run_and_resume_through_cli(mini, tmp_path, capsys):
    repo = mini({"src/shop2/__init__.py": "", "src/shop2/core.py": CORE, "tests/test_core.py": TESTS}, name="shop2")

    def handler(method, path, headers, body):
        user = json.loads(body)["messages"][1]["content"]
        text = REPLY if "Current definition" in user else "тестів не буде"
        return 200, {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}

    out = tmp_path / "out"
    with http_server(handler) as (url, log):
        cfg = tmp_path / "cfg.toml"
        cfg.write_text(textwrap.dedent(f"""
            diff_examples = 20
            [executor]
            model = "fake-exec"
            base_url = "{url}/v1"
            [quality]
            threshold = 3
            [policy]
            accept_base = 0.999
            accept_slope = 0.0
            [mutation]
            max_mutants = 8
            timeout = 30
        """))
        assert main(["run", "--repo", str(repo), "--config", str(cfg), "--out", str(out), "--no-wait"]) == 0
        first = capsys.readouterr().out
        assert "awaiting_review" in first and "shop2.core.classify" in first
        assert {json.loads(r["body"])["model"] for r in log} == {"fake-exec"}
        assert any("Current definition" in json.loads(r["body"])["messages"][1]["content"] for r in log)

        handle = "shop2_core_classify"
        assert (out / "reviews" / f"{handle}.md").exists()
        (out / "reviews" / f"{handle}.verdict").write_text("merge\n", encoding="utf-8")
        assert main(["resume", "--config", str(cfg), "--out", str(out)]) == 0
    final = capsys.readouterr().out
    assert "статус: done" in final and "прийнято 1 з 1" in final and "accepted" in final
    report = json.loads((out / "run" / "report.json").read_text(encoding="utf-8"))
    assert report["summary"]["accepted"] == 1
    assert report["summary"]["llm_usage"]["executor"]["calls"] == 1 and report["summary"]["llm_usage"]["executor"]["prompt_tokens"] == 5
    assert report["summary"]["llm_usage"]["testgen"]["calls"] == 1      # витрати накопичуються в стані й переживають перезапуск
    assert "bisect" in (out / "run" / "work" / "src/shop2/core.py").read_text()


def test_run_returns_nonzero_on_error(mini, tmp_path, capsys):
    repo = mini({"src/shop2/__init__.py": "", "src/shop2/core.py": CORE})          # без тестів
    cfg = tmp_path / "cfg.toml"
    cfg.write_text('[executor]\nmodel = "m"\nbase_url = "http://127.0.0.1:1/v1"\n[quality]\nthreshold = 3\n')
    assert main(["run", "--repo", str(repo), "--config", str(cfg), "--out", str(tmp_path / "o")]) == 1
    assert "немає тестів" in capsys.readouterr().out


# ------------------------------------------------------------------ приклад конфігурації та скрипт перевірки Sonar

ROOT = Path(__file__).resolve().parents[1]


def test_example_config_builds_services(tmp_path):
    cfg = tomllib.loads((ROOT / "examples" / "config.example.toml").read_text(encoding="utf-8"))
    svc = services_from_config(cfg, tmp_path)
    assert svc.judge is not None and svc.judge.model.name != svc.executor.model.name
    assert svc.policy.accept_base == 0.90 and svc.review.dir == tmp_path / "reviews"


def test_sonar_smoke_script_against_fake_server(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("sonar_smoke", ROOT / "scripts" / "sonar_smoke.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def handler(method, path, headers, body):
        if path.startswith("/api/issues/search"):
            return 200, {"issues": [{"key": "K1", "rule": "python:S3776", "component": "p:src/a.py", "line": 3,
                                     "message": "Cognitive Complexity", "effort": "20min"}], "paging": {"total": 1}}
        return 200, {"component": {"measures": [{"metric": "ncloc", "value": "42"}]}}

    with http_server(handler) as (url, _):
        monkeypatch.setenv("SONAR_TOKEN", "SECRET-TOKEN")
        monkeypatch.setattr(sys, "argv", ["sonar_smoke", "--organization", "o", "--project", "p", "--base-url", url])
        assert mod.main() == 0
    out = capsys.readouterr().out
    assert "зауважень (py): 1" in out and "python:S3776" in out and "ncloc" in out and "SECRET-TOKEN" not in out
    monkeypatch.delenv("SONAR_TOKEN")
    monkeypatch.setattr(sys, "argv", ["sonar_smoke", "--organization", "o", "--project", "p"])
    assert mod.main() == 2

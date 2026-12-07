"""Командний рядок: ``reeng demo`` і ``reeng run --repo ... --config ... --out ...``."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tomllib
from pathlib import Path

from .agents import Executor, Judge, TestGenerator
from .autonomy import AutonomyPolicy
from .graph import Services, resume_campaign, run_campaign
from .llm import OpenAICompatModel
from .mutation import AstMutationBackend
from .planner import Budget
from .quality import ProxyQualityProvider
from .review import FileReviewChannel, GitHubPRChannel


def _model(cfg: dict) -> OpenAICompatModel:
    key = os.environ.get(cfg.get("api_key_env", ""), None) if cfg.get("api_key_env") else cfg.get("api_key")
    return OpenAICompatModel(name=cfg["model"], base_url=cfg.get("base_url", "http://localhost:11434/v1"),
                             api_key=key, temperature=cfg.get("temperature", 0.0), seed=cfg.get("seed", 0))


def services_from_config(cfg: dict, out: Path) -> Services:
    ex_cfg = cfg["executor"]
    executor_model = _model(ex_cfg)
    tg_model = _model(cfg["testgen"]) if "testgen" in cfg else executor_model
    judge = None
    if "judge" in cfg:
        judge_model = _model(cfg["judge"])
        if judge_model.name == executor_model.name:
            raise SystemExit("LLM-суддя має бути іншою моделлю, ніж Виконавець змін")
        judge = Judge(judge_model)
    q = cfg.get("quality", {})
    if q.get("provider", "proxy") == "sonar":
        from .sonar import SonarClient, SonarProvider, SonarScanner

        s = cfg["sonar"]
        client = SonarClient(os.environ[s.get("token_env", "SONAR_TOKEN")], s["organization"], s["project_key"],
                             s.get("base_url", "https://sonarcloud.io"))
        quality = SonarProvider(client, SonarScanner(client, sources=s.get("sources", "src")))
    else:
        quality = ProxyQualityProvider(q.get("threshold", 10))
    r = cfg.get("review", {})
    if r.get("channel", "file") == "github":
        review = GitHubPRChannel(r["repo"], os.environ.get(r.get("token_env", "GITHUB_TOKEN")), base=r.get("base", "main"))
    else:
        review = FileReviewChannel(out / r.get("dir", "reviews"))
    b = cfg.get("budget", {})
    mut = cfg.get("mutation", {})
    backend = AstMutationBackend(max_mutants=mut.get("max_mutants", 30), timeout=mut.get("timeout", 60))
    return Services(
        executor=Executor(executor_model), testgen=TestGenerator(tg_model, backend=backend),
        judge=judge, review=review, quality=quality, mutation=backend,
        policy=AutonomyPolicy(**cfg.get("policy", {})),
        budget=Budget(b.get("cost", 20.0), b.get("attention", 200.0), b.get("risk", 6.0)),
        kind=cfg.get("kind", "refactor"), diff_examples=cfg.get("diff_examples", 40),
    )


def _trace(name: str, state: dict, upd: dict, sec: float) -> None:
    """Журнал ходу кампанії (``--verbose``): один рядок на вузол графа."""
    cur = (upd.get("current") or state.get("current") or {}).get("symbol", "")
    ev = upd.get("evidence") or {}
    if name == "init":
        b = upd.get("baseline", {})
        msg = f"робоча копія створена; базові тести проєкту: {b.get('passed', 0)} пройшло"
    elif name == "analyze":
        msg = f"кандидатів на зміну: {len(upd['candidates'])}; технічний борг: {upd['debt_before']} хв"
    elif name == "plan":
        msg = f"у план узято змін: {len(upd['plan'])}; очікувана вигода: {upd['plan_info']['benefit']} хв"
    elif name == "pick":
        msg = cur if upd.get("current") else "черга порожня"
    elif name == "gen_tests":
        sn = upd.get("safety") or {}
        msg = f"страхувальних тестів: {sn.get('n_tests', 0)}; мутаційна оцінка: {sn.get('mutation_score')}"
    elif name == "propose":
        p = upd.get("patch")
        msg = f"пропозиція зміни: {p['diff_lines']} рядків diff" if p else "пропозицію відхилено"
    elif name == "verify":
        msg = (f"тести проєкту: {'так' if ev.get('tests_ok') else 'ні'}; мутації: {ev.get('mutation_score')}; "
               f"диференційне: {ev.get('diff_status')} ({ev.get('diff_examples')} входів); суддя: {ev.get('judge_score')}"
               f"\n{'':21}→ індекс довіри T={upd['trust']:.2f}, маршрут {upd['route']}")
    elif name == "open_review":
        msg = "запит до людини створено; кампанія зупиняється до вердикту"
    elif name == "await_review":
        msg = f"вердикт людини отримано: {'прийняти' if (upd.get('verdict') or {}).get('merge') else 'відхилити'}; кампанія відновлена з контрольної точки"
    elif name == "accept":
        msg = f"зміну прийнято; тести проєкту після зміни: {upd['baseline']['passed']} пройшло"
    elif name == "reject":
        why = (state.get("reasons") or ["—"])[0]
        msg = f"зміну відхилено: {why}"
    else:
        msg = "підсумковий звіт записано в run/report.json"
    print(f"[{sec:5.1f} с] {name:<12} {msg}", flush=True)


def _print_result(res: dict) -> None:
    print(f"\nстатус: {res['status']}")
    if res["status"] == "awaiting_review":
        print(f"очікується вердикт людини: {res['pending']}")
        return
    if res.get("summary", {}).get("error"):
        print("помилка:", res["summary"]["error"])
        return
    print("\nрішення за змінами:")
    for e in res["ledger"]:
        who = "людина" if e["human"] else "автоматично"
        t = "—" if e["trust"] is None else f"{e['trust']:.2f}"
        print(f"  {e['symbol']:<40} T={t:<5} маршрут={e['route']:<13} → {e['decision']:<9} ({who})")
        for r in e["reasons"]:
            print(f"      · {r}")
    s = res["summary"]
    print(f"\nтехборг, хв: {s['debt_before']} → {s['debt_after']}; прийнято {s['accepted']} з {s['changes_planned']}; "
          f"переглядів людиною: {s['human_reviews']}; увага: {s['human_attention']:.1f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reeng", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="демонстрація на examples/toy_shop зі скриптованими «моделями»")
    d.add_argument("--repo", type=Path, default=None, help="шлях до toy_shop (за замовчуванням — з репозиторію)")
    d.add_argument("--out", type=Path, default=Path("reeng_demo_out"))
    d.add_argument("--verbose", action="store_true", help="показувати хід кампанії по вузлах графа")
    r = sub.add_parser("run", help="кампанія на реальному репозиторії за конфігурацією TOML")
    r.add_argument("--repo", type=Path, required=True)
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--no-wait", action="store_true", help="зупинитися на першому запиті до людини")
    c = sub.add_parser("resume", help="відновити кампанію з контрольної точки")
    c.add_argument("--config", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    if a.cmd == "demo":
        from .demo import run_demo

        repo = a.repo or Path(__file__).resolve().parents[2] / "examples" / "toy_shop"
        if a.out.exists():
            shutil.rmtree(a.out)
        _print_result(run_demo(repo, a.out, trace=_trace if a.verbose else None))
        return 0
    cfg = tomllib.loads(Path(a.config).read_text(encoding="utf-8"))
    svc = services_from_config(cfg, a.out)
    if a.cmd == "run":
        res = run_campaign(a.repo, a.out / "run", svc, wait=not a.no_wait)
    else:
        res = resume_campaign(a.out / "run", svc, wait=True)
    _print_result(res)
    return 0 if res["status"] in ("done", "awaiting_review") else 1


if __name__ == "__main__":
    sys.exit(main())

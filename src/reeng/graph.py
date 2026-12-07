"""Оркестратор на LangGraph: цикл «аналіз → план → (тести → зміна → верифікація → маршрут)* → звіт».

Стан зберігається в контрольних точках SQLite. Для змін, що потребують людини, граф
зупиняється (``interrupt``) і відновлюється після вердикту; процес можна перезапустити між
зупинкою й відновленням. Побічні дії (відкриття PR) виконуються в окремому вузлі ДО зупинки,
бо при відновленні LangGraph повторно виконує вузол із зупинкою з початку.
"""

from __future__ import annotations

import ast
import functools
import json
import operator
import shutil
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .agents import Executor, Judge, Patch, PatchRejected, SafetyNet, TestGenerator
from .analysis import build_candidates, collect_model, git_churn, module_name, run_coverage, total_debt
from .autonomy import AutonomyPolicy, Route
from .models import Candidate
from .mutation import AstMutationBackend, MutationBackend
from .planner import Budget, Weights, greedy_plan
from .quality import ProxyQualityProvider, QualityProvider
from .review import ReviewChannel, ReviewRequest, make_change_branch
from .sandbox import git
from .testrun import TestRun, run_pytest
from .trust import Evidence, TrustModel
from .verify import verify_change


@dataclass
class Services:
    executor: Executor
    testgen: TestGenerator | None
    judge: Judge | None
    review: ReviewChannel
    quality: QualityProvider = field(default_factory=lambda: ProxyQualityProvider(10))
    mutation: MutationBackend = field(default_factory=AstMutationBackend)
    policy: AutonomyPolicy = field(default_factory=AutonomyPolicy)
    trust_model: TrustModel = field(default_factory=TrustModel)
    budget: Budget = Budget(cost=20.0, attention=200.0, risk=6.0)
    weights: Weights = Weights()
    kind: str = "refactor"
    diff_examples: int = 40
    test_timeout: float = 120.0
    trace: Any = None  # необов'язкова функція (вузол, стан, оновлення, секунди) для журналу ходу кампанії


def _merge_usage(a: dict | None, b: dict | None) -> dict:
    """Редуктор: додає витрати токенів за ролями (executor / testgen / judge)."""
    out = {role: dict(u) for role, u in (a or {}).items()}
    for role, u in (b or {}).items():
        cur = out.setdefault(role, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        for k in cur:
            cur[k] += int(u.get(k, 0))
    return out


class CampaignState(TypedDict, total=False):
    repo: str
    run_dir: str
    workdir: str
    branch: str
    baseline: dict
    candidates: list[dict]
    debt_before: float
    plan: list[str]
    plan_info: dict
    cursor: int
    current: dict | None
    safety: dict | None
    patch: dict | None
    evidence: dict | None
    trust: float
    route: str
    reasons: list[str]
    review: dict | None
    verdict: dict | None
    ledger: Annotated[list, operator.add]
    usage: Annotated[dict, _merge_usage]
    summary: dict


# ------------------------------------------------------------------ допоміжне

def relocate(workdir: Path, cand: Candidate) -> Candidate | None:
    """Знаходить функцію за іменем у поточному файлі (рядки зсуваються після прийнятих змін)."""
    path = Path(workdir) / cand.file
    if not path.exists():
        return None
    mod = module_name(Path(cand.file))
    if not cand.symbol.startswith(mod + "."):
        return None
    parts = cand.symbol[len(mod) + 1:].split(".")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return None
    body = tree.body
    for cls in parts[:-1]:
        nxt = next((n for n in body if isinstance(n, ast.ClassDef) and n.name == cls), None)
        if nxt is None:
            return None
        body = nxt.body
    node = next((n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == parts[-1]), None)
    if node is None:
        return None
    start = min([node.lineno, *[d.lineno for d in node.decorator_list]])
    delta = start - cand.start
    moved = Candidate.from_dict(cand.to_dict())
    moved.start, moved.end = start, node.end_lineno or node.lineno
    moved.issues = [
        type(i)(**{**asdict(i), "line": None if i.line is None else i.line + delta,
                   "end_line": None if i.end_line is None else i.end_line + delta})
        for i in cand.issues
    ]
    return moved


def _init_workspace(repo: Path, run_dir: Path) -> tuple[Path, str]:
    work = run_dir / "work"
    branch = f"reeng/{run_dir.name}/main"  # гілка кампанії
    if work.exists():
        return work, branch
    shutil.copytree(repo, work, ignore=shutil.ignore_patterns(
        ".venv", "venv", "__pycache__", "*.pyc", ".pytest_cache", ".mypy_cache", ".coverage*", ".reeng"))
    if not (work / ".git").exists():
        git(work, "init", "-q")
        git(work, "add", "-A")
        git(work, "commit", "-q", "-m", "reeng: початковий стан")
    git(work, "checkout", "-q", "-B", branch)
    return work, branch


def _commit(work: Path, files: dict[str, str], message: str) -> None:
    for rel, text in files.items():
        p = work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    git(work, "add", "-A")
    git(work, "commit", "-q", "-m", message)


def _files_of(state: CampaignState) -> dict[str, str]:
    patch = state["patch"]
    files = {patch["file"]: patch["new_text"]}
    if state.get("safety"):
        files[state["safety"]["rel_path"]] = state["safety"]["code"]
    return files


def _snap(model: Any) -> tuple[int, int, int] | None:
    u = getattr(model, "usage", None)
    return None if u is None else (u.calls, u.prompt_tokens, u.completion_tokens)


def _delta(role: str, model: Any, before: tuple[int, int, int] | None) -> dict:
    """Витрати моделі за час роботи вузла; зберігаються в стані, тож переживають перезапуск процесу."""
    after = _snap(model)
    if before is None or after is None:
        return {}
    return {role: {"calls": after[0] - before[0], "prompt_tokens": after[1] - before[1],
                   "completion_tokens": after[2] - before[2]}}


# ------------------------------------------------------------------ граф

def _traced(svc: Services, name: str, fn):
    """Обгортка вузла: після виконання викликає svc.trace (якщо задано), щоб показати хід кампанії."""
    if svc.trace is None:
        return fn

    @functools.wraps(fn)
    def wrapper(state):
        t0 = time.monotonic()
        upd = fn(state)
        svc.trace(name, state, upd, time.monotonic() - t0)
        return upd
    return wrapper


def build_graph(svc: Services, checkpointer=None):
    def init(state: CampaignState) -> dict:
        repo, run_dir = Path(state["repo"]), Path(state["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        work, branch = _init_workspace(repo, run_dir)
        baseline = run_pytest(work, timeout=svc.test_timeout)
        out: dict = {"workdir": str(work), "branch": branch, "baseline": baseline.to_dict(),
                     "cursor": -1, "ledger": []}
        if not baseline.ok or baseline.no_tests:
            reason = "у проєкті немає тестів" if baseline.no_tests else "базові тести проєкту не проходять"
            out["summary"] = {"error": f"{reason}: верифікація неможлива"}
        return out

    def analyze(state: CampaignState) -> dict:
        work = Path(state["workdir"])
        model = collect_model(work)
        issues = svc.quality.issues(work)
        cands = build_candidates(model, issues, run_coverage(work), git_churn(work), kind=svc.kind)
        return {"candidates": [c.to_dict() for c in cands], "debt_before": total_debt(issues)}

    def plan(state: CampaignState) -> dict:
        cands = [Candidate.from_dict(d) for d in state["candidates"]]
        p = greedy_plan(cands, svc.budget, svc.weights)
        return {"plan": p.ids(), "plan_info": {
            "n_candidates": len(cands), "benefit": p.benefit, "used": p.used, "skipped": p.skipped}}

    def pick(state: CampaignState) -> dict:
        i = state.get("cursor", -1) + 1
        blank = {"safety": None, "patch": None, "evidence": None, "trust": None, "route": None,
                 "reasons": [], "review": None, "verdict": None}
        if i >= len(state["plan"]):
            return {"cursor": i, "current": None, **blank}
        raw = next(d for d in state["candidates"] if d["id"] == state["plan"][i])
        moved = relocate(Path(state["workdir"]), Candidate.from_dict(raw))
        if moved is None:
            return {"cursor": i, **blank, "current": raw, "route": Route.REJECT.value,
                    "reasons": ["функцію не знайдено в поточній версії файлу"], "trust": 0.0}
        return {"cursor": i, "current": moved.to_dict(), **blank}

    def gen_tests(state: CampaignState) -> dict:
        if svc.testgen is None:
            return {"safety": None}
        before = _snap(svc.testgen.model)
        net = svc.testgen.generate(Path(state["workdir"]), Candidate.from_dict(state["current"]))
        return {"safety": asdict(net) if net else None, "usage": _delta("testgen", svc.testgen.model, before)}

    def propose(state: CampaignState) -> dict:
        model = svc.executor.model
        before = _snap(model)
        try:
            patch = svc.executor.propose(Path(state["workdir"]), Candidate.from_dict(state["current"]))
        except PatchRejected as e:
            return {"patch": None, "route": Route.REJECT.value, "trust": 0.0,
                    "reasons": [f"пропозицію відхилено: {e}"], "usage": _delta("executor", model, before)}
        return {"patch": asdict(patch), "usage": _delta("executor", model, before)}

    def verify(state: CampaignState) -> dict:
        cand = Candidate.from_dict(state["current"])
        safety = SafetyNet(**state["safety"]) if state.get("safety") else None
        judge_model = getattr(svc.judge, "model", None)
        before = _snap(judge_model)
        ev = verify_change(
            Path(state["workdir"]), cand, Patch(**state["patch"]), safety, TestRun.from_dict(state["baseline"]),
            quality=svc.quality, mutation=svc.mutation, judge=svc.judge, trust_model=svc.trust_model,
            diff_examples=svc.diff_examples, test_timeout=svc.test_timeout,
        )
        hard = svc.trust_model.hard_fail(ev)
        trust = svc.trust_model.trust(ev)
        route = svc.policy.route(trust, cand.radius, hard is not None)
        reasons = [hard] if hard else []
        if route in (Route.REVIEW_DEEP, Route.REVIEW_LIGHT):
            reasons.append(f"T={trust:.2f} нижче порога автоприйняття {svc.policy.accept_threshold(cand.radius):.2f}"
                           f" (радіус впливу {cand.radius:.2f})")
        return {"evidence": ev.to_dict(), "trust": trust, "route": route.value, "reasons": reasons,
                "usage": _delta("judge", judge_model, before)}

    def open_review(state: CampaignState) -> dict:
        cand, patch = Candidate.from_dict(state["current"]), state["patch"]
        run_id = Path(state["run_dir"]).name
        branch = f"reeng/{run_id}/changes/{cand.id}"  # гілка зміни (не конфліктує з гілкою кампанії)
        make_change_branch(Path(state["workdir"]), state["branch"], branch, _files_of(state),
                           f"reeng: {cand.symbol} (T={state['trust']:.2f})")
        ev = Evidence.from_dict(state["evidence"])
        req = ReviewRequest(
            change_id=cand.id, symbol=cand.symbol, route=state["route"], trust=state["trust"], radius=cand.radius,
            evidence=state["evidence"], contributions=svc.trust_model.contributions(ev), reasons=state["reasons"],
            diff=patch["diff"], diff_lines=patch["diff_lines"], branch=branch,
        )
        if hasattr(svc.review, "bind"):
            svc.review.bind(Path(state["workdir"]))  # type: ignore[attr-defined]
        return {"review": {"handle": svc.review.open(req), "branch": branch}}

    def await_review(state: CampaignState) -> dict:
        cand = state["current"]
        verdict = interrupt({"handle": state["review"]["handle"], "change": cand["id"],
                             "symbol": cand["symbol"], "route": state["route"]})
        return {"verdict": verdict}

    def ledger_entry(state: CampaignState, decision: str, human: bool) -> dict:
        cand = state["current"]
        patch = state.get("patch") or {}
        route = Route(state["route"]) if state.get("route") else Route.REJECT
        diff_lines = patch.get("diff_lines", 0)
        return {
            "id": cand["id"], "symbol": cand["symbol"], "decision": decision, "human": human,
            "route": route.value, "trust": state.get("trust"), "radius": cand["radius"],
            "benefit": cand["benefit"], "diff_lines": diff_lines,
            "attention": svc.policy.attention(route, diff_lines) if human else 0.0,
            "reasons": state.get("reasons", []), "evidence": state.get("evidence"),
            "verdict": state.get("verdict"),
        }

    def accept(state: CampaignState) -> dict:
        work = Path(state["workdir"])
        cand = state["current"]
        human = state["route"] in (Route.REVIEW_DEEP.value, Route.REVIEW_LIGHT.value)
        synced = False
        if human and state.get("review"):
            synced = svc.review.after_merge(state["review"]["handle"], work)
        if not synced:
            _commit(work, _files_of(state), f"reeng: {cand['symbol']} (T={state['trust']:.2f})")
        baseline = run_pytest(work, timeout=svc.test_timeout)
        return {"baseline": baseline.to_dict(), "ledger": [ledger_entry(state, "accepted", human)]}

    def reject(state: CampaignState) -> dict:
        human = state.get("verdict") is not None
        return {"ledger": [ledger_entry(state, "rejected", human)]}

    def finalize(state: CampaignState) -> dict:
        work, run_dir = Path(state["workdir"]), Path(state["run_dir"])
        ledger = state.get("ledger", [])
        acc = [e for e in ledger if e["decision"] == "accepted"]
        debt_after = total_debt(svc.quality.issues(work))
        summary = {
            "debt_before": state.get("debt_before"), "debt_after": debt_after,
            "changes_planned": len(state["plan"]), "accepted": len(acc),
            "auto_accepted": sum(1 for e in acc if not e["human"]),
            "human_reviews": sum(1 for e in ledger if e["human"]),
            "rejected": sum(1 for e in ledger if e["decision"] == "rejected"),
            "rejected_by_counterexample": sum(
                1 for e in ledger if e["decision"] == "rejected" and any("розбіжн" in r or "регресі" in r for r in e["reasons"])),
            "human_attention": sum(e["attention"] for e in ledger),
            "plan_info": state.get("plan_info"),
            "llm_usage": state.get("usage", {}),
        }
        (run_dir / "report.json").write_text(
            json.dumps({"summary": summary, "ledger": ledger}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return {"summary": summary}

    g = StateGraph(CampaignState)
    for name, fn in [("init", init), ("analyze", analyze), ("plan", plan), ("pick", pick), ("gen_tests", gen_tests),
                     ("propose", propose), ("verify", verify), ("open_review", open_review),
                     ("await_review", await_review), ("accept", accept), ("reject", reject), ("finalize", finalize)]:
        g.add_node(name, _traced(svc, name, fn))
    g.add_edge(START, "init")
    g.add_conditional_edges("init", lambda s: "end" if s.get("summary", {}).get("error") else "analyze",
                            {"end": END, "analyze": "analyze"})
    g.add_edge("analyze", "plan")
    g.add_edge("plan", "pick")
    g.add_conditional_edges(
        "pick", lambda s: "finalize" if s.get("current") is None else ("reject" if s.get("route") == "reject" else "gen_tests"),
        {"finalize": "finalize", "reject": "reject", "gen_tests": "gen_tests"})
    g.add_edge("gen_tests", "propose")
    g.add_conditional_edges("propose", lambda s: "verify" if s.get("patch") else "reject",
                            {"verify": "verify", "reject": "reject"})
    g.add_conditional_edges(
        "verify",
        lambda s: {"auto_accept": "accept", "reject": "reject"}.get(s["route"], "open_review"),
        {"accept": "accept", "reject": "reject", "open_review": "open_review"})
    g.add_edge("open_review", "await_review")
    g.add_conditional_edges("await_review", lambda s: "accept" if (s.get("verdict") or {}).get("merge") else "reject",
                            {"accept": "accept", "reject": "reject"})
    g.add_edge("accept", "pick")
    g.add_edge("reject", "pick")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


# ------------------------------------------------------------------ запуск і відновлення

def _open_saver(run_dir: Path) -> tuple[SqliteSaver, sqlite3.Connection]:
    conn = sqlite3.connect(str(Path(run_dir) / "checkpoints.sqlite"), check_same_thread=False)
    return SqliteSaver(conn), conn


def _config(run_dir: Path) -> dict:
    return {"configurable": {"thread_id": Path(run_dir).name}, "recursion_limit": 2000}


def _drive(graph, cfg: dict, result: dict, svc: Services, wait: bool, poll_interval: float, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while result.get("__interrupt__"):
        info = result["__interrupt__"][0].value
        verdict = svc.review.poll(info["handle"])
        while verdict is None and wait and time.monotonic() < deadline:
            time.sleep(poll_interval)
            verdict = svc.review.poll(info["handle"])
        if verdict is None:
            return {"status": "awaiting_review", "pending": info, "ledger": result.get("ledger", [])}
        result = graph.invoke(Command(resume={"merge": verdict.merge, "comment": verdict.comment}), cfg)
    return {"status": "done" if not result.get("summary", {}).get("error") else "error",
            "summary": result.get("summary"), "ledger": result.get("ledger", []),
            "workdir": result.get("workdir"), "branch": result.get("branch")}


def run_campaign(repo: Path, run_dir: Path, svc: Services, *, wait: bool = True,
                 poll_interval: float = 1.0, timeout: float = 3600.0) -> dict:
    """Запускає кампанію реінжинірингу. При ``wait=False`` повертається на першій зупинці для людини."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    saver, conn = _open_saver(run_dir)
    try:
        graph = build_graph(svc, saver)
        cfg = _config(run_dir)
        result = graph.invoke({"repo": str(Path(repo).resolve()), "run_dir": str(run_dir.resolve())}, cfg)
        return _drive(graph, cfg, result, svc, wait, poll_interval, timeout)
    finally:
        conn.close()


def resume_campaign(run_dir: Path, svc: Services, *, wait: bool = False,
                    poll_interval: float = 1.0, timeout: float = 3600.0) -> dict:
    """Відновлює кампанію з контрольної точки (після перезапуску процесу) і чекає вердикт каналу."""
    run_dir = Path(run_dir)
    saver, conn = _open_saver(run_dir)
    try:
        graph = build_graph(svc, saver)
        cfg = _config(run_dir)
        snap = graph.get_state(cfg)
        if not snap.next:
            vals = snap.values
            return {"status": "done", "summary": vals.get("summary"), "ledger": vals.get("ledger", [])}
        pending = [i for t in snap.tasks for i in t.interrupts]
        if not pending:
            raise RuntimeError("кампанія зупинена не на запиті до людини; повторний запуск не підтримується")
        fake = {"__interrupt__": pending, "ledger": snap.values.get("ledger", [])}
        return _drive(graph, cfg, fake, svc, wait, poll_interval, timeout)
    finally:
        conn.close()

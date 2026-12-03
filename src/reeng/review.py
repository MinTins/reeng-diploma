"""Канал погодження змін людиною (розділи 2.6, 3.4).

Контракт ``ReviewChannel``: ``open`` публікує зміну на перегляд і повертає ідентифікатор,
``poll`` повертає вердикт, щойно він з'являється, ``after_merge`` дає каналу змогу
синхронізувати робочу копію після прийняття (потрібно для GitHub Pull Request).
Реалізації: файловий канал (демонстрація), імітація людини за еталоном (масові прогони
експерименту, обмеження оцінки H3), GitHub Pull Request.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Protocol

from .sandbox import git


@dataclass
class ReviewRequest:
    change_id: str
    symbol: str
    route: str
    trust: float
    radius: float
    evidence: dict
    contributions: dict
    reasons: list[str]
    diff: str
    diff_lines: int
    branch: str = ""
    title: str = ""


@dataclass
class ReviewVerdict:
    merge: bool
    comment: str = ""


class ReviewChannel(Protocol):
    def open(self, req: ReviewRequest) -> str: ...
    def poll(self, handle: str) -> ReviewVerdict | None: ...
    def after_merge(self, handle: str, workdir: Path) -> bool: ...


def _mark(v) -> str:
    return {True: "так", False: "ні", None: "—"}.get(v, str(v))


def render_review_body(req: ReviewRequest) -> str:
    """Текст запиту на перегляд (опис Pull Request): план, індекс довіри, таблиця доказів, diff."""
    e = req.evidence
    rows = [
        ("Тести проєкту пройшли", _mark(e.get("tests_ok")), f"регресій: {e.get('test_regressions', 0)}"),
        ("Характеризаційні тести (страховка)", _mark(e.get("safety_ok")), f"тестів: {e.get('safety_tests', 0)}"),
        ("Мутаційна перевірка ділянки", "—" if e.get("mutation_score") is None else f"{e['mutation_score']:.2f}",
         f"мутантів: {e.get('mutants_total', 0)}"),
        ("Диференційне тестування", e.get("diff_status", "na"), f"входів: {e.get('diff_examples', 0)}"),
        ("Повторний аналіз якості", "—" if e.get("resolved_ratio") is None else f"усунено {e['resolved_ratio']:.0%}",
         f"нових зауважень: {e.get('new_issues', 0)}"),
        ("LLM-суддя (інша модель)", "—" if e.get("judge_score") is None else f"{e['judge_score']:.2f}", ""),
    ]
    table = "| Доказ | Результат | Деталі |\n|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)
    contrib = ", ".join(f"{k}: {v:+.2f}" for k, v in req.contributions.items())
    diff = req.diff.splitlines()
    diff_txt = "\n".join(diff[:200]) + (f"\n… (ще {len(diff) - 200} рядків)" if len(diff) > 200 else "")
    reasons = "\n".join(f"- {r}" for r in req.reasons) or "- —"
    return (
        f"## Зміна `{req.symbol}`\n\n"
        f"**Індекс довіри:** {req.trust:.2f} · **радіус впливу:** {req.radius:.2f} · **маршрут:** `{req.route}`\n\n"
        f"{table}\n\nВнески в логіт індексу довіри: {contrib}\n\n"
        f"Причини, через які потрібна людина:\n{reasons}\n\n"
        f"```diff\n{diff_txt}\n```\n\n"
        "**Як відповісти:** прийняти — merge; відхилити — close без merge.\n"
    )


class FileReviewChannel:
    """Файловий канал: запит у ``<dir>/<id>.md``, вердикт — файл ``<dir>/<id>.verdict`` (merge|close)."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def open(self, req: ReviewRequest) -> str:
        (self.dir / f"{req.change_id}.md").write_text(render_review_body(req), encoding="utf-8")
        (self.dir / f"{req.change_id}.json").write_text(
            json.dumps(asdict(req), ensure_ascii=False, indent=2), encoding="utf-8")
        return req.change_id

    def poll(self, handle: str) -> ReviewVerdict | None:
        p = self.dir / f"{handle}.verdict"
        if not p.exists():
            return None
        lines = p.read_text(encoding="utf-8").strip().splitlines() or [""]
        return ReviewVerdict(merge=lines[0].strip().lower() == "merge", comment="\n".join(lines[1:]))

    def after_merge(self, handle: str, workdir: Path) -> bool:
        return False


class SimulatedReviewChannel:
    """Імітація людини в масових прогонах: рішення дає еталон (``oracle``), а не людина."""

    def __init__(self, oracle: Callable[[ReviewRequest], bool]):
        self.oracle = oracle
        self.requests: dict[str, ReviewRequest] = {}

    def open(self, req: ReviewRequest) -> str:
        self.requests[req.change_id] = req
        return req.change_id

    def poll(self, handle: str) -> ReviewVerdict | None:
        return ReviewVerdict(merge=bool(self.oracle(self.requests[handle])), comment="імітація за еталоном")

    def after_merge(self, handle: str, workdir: Path) -> bool:
        return False


def make_change_branch(workdir: Path, base_branch: str, branch: str, files: Mapping[str, str], message: str) -> None:
    """Створює гілку зі зміною від поточної гілки кампанії й повертається на базову гілку."""
    workdir = Path(workdir)
    git(workdir, "checkout", "-B", branch)
    try:
        for rel, text in files.items():
            p = workdir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        git(workdir, "add", "-A")
        git(workdir, "commit", "-m", message)
    finally:
        git(workdir, "checkout", base_branch)


class GitHubPRChannel:
    """Pull Request у форку: відкриття, опитування статусу (без вебхуків), синхронізація після merge.

    Базова гілка PR — гілка кампанії (``base``), яку потрібно мати у віддаленому репозиторії.
    ``gh`` — об'єкт PyGithub (можна підставити імітацію); за замовчуванням створюється з токена.
    """

    def __init__(self, repo_full_name: str, token: str | None = None, base: str = "main",
                 remote: str = "origin", gh=None):
        self.repo_full_name = repo_full_name
        self.token = token
        self.base = base
        self.remote = remote
        self._gh = gh
        self._workdir: Path | None = None

    def _repo(self):
        if self._gh is None:
            from github import Auth, Github

            self._gh = Github(auth=Auth.Token(self.token or ""))
        return self._gh.get_repo(self.repo_full_name)

    def bind(self, workdir: Path) -> "GitHubPRChannel":
        self._workdir = Path(workdir)
        return self

    def open(self, req: ReviewRequest) -> str:
        if self._workdir is None:
            raise RuntimeError("GitHubPRChannel.bind(workdir) має бути викликано до open()")
        git(self._workdir, "push", "--set-upstream", self.remote, req.branch)
        pr = self._repo().create_pull(
            title=req.title or f"reeng: {req.symbol} (T={req.trust:.2f})",
            body=render_review_body(req), head=req.branch, base=self.base,
        )
        return str(pr.number)

    def poll(self, handle: str) -> ReviewVerdict | None:
        pr = self._repo().get_pull(int(handle))
        if getattr(pr, "merged", False):
            return ReviewVerdict(True)
        if getattr(pr, "state", "open") == "closed":
            return ReviewVerdict(False)
        return None

    def after_merge(self, handle: str, workdir: Path) -> bool:
        """Підтягує злиту зміну з віддаленої базової гілки (fast-forward)."""
        git(workdir, "fetch", self.remote, self.base)
        r = git(workdir, "merge", "--ff-only", "FETCH_HEAD", check=False)
        return r.returncode == 0

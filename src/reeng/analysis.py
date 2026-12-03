"""Аналітик: модель системи, метрики якості, технічний борг, кандидати у зміни.

Відповідає розділу 2.3 плану. Модель системи — це граф імпортів модулів і наближений
граф викликів функцій (без аналізу типів, лише розв'язання імен у межах проєкту).
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import networkx as nx
from radon.complexity import cc_visit

from .models import Candidate, Issue
from .sandbox import project_env, run_cmd

EXCLUDE_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "build", "dist", "node_modules",
    ".tox", ".mypy_cache", ".pytest_cache", ".reeng", ".scannerwork", "site-packages",
}


# ---------------------------------------------------------------- файли й модулі

def is_test_file(rel: Path) -> bool:
    name = rel.name
    return (
        any(p in ("tests", "test") for p in rel.parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def iter_source_files(root: Path, include_tests: bool = False) -> list[Path]:
    out: list[Path] = []
    for p in sorted(Path(root).rglob("*.py")):
        rel = p.relative_to(root)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if not include_tests and is_test_file(rel):
            continue
        out.append(p)
    return out


def module_name(rel: Path) -> str:
    parts = list(rel.with_suffix("").parts)
    if parts and parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


# ---------------------------------------------------------------- модель системи

@dataclass
class FuncInfo:
    qualname: str          # «пакет.модуль.функція» / «пакет.модуль.Клас.метод»
    module: str
    file: str              # POSIX-шлях відносно кореня
    start: int             # перший рядок (разом з декораторами)
    end: int
    cc: int = 1            # цикломатична складність (radon)
    cls: str | None = None
    calls: list[str] = field(default_factory=list)  # сирі імена викликів


@dataclass
class ModuleInfo:
    name: str
    file: str
    is_package: bool
    imports: dict[str, str] = field(default_factory=dict)  # псевдонім -> повне ім'я
    imported_modules: set[str] = field(default_factory=set)
    classes: set[str] = field(default_factory=set)


@dataclass
class SystemModel:
    functions: dict[str, FuncInfo]
    modules: dict[str, ModuleInfo]
    import_graph: nx.DiGraph
    call_graph: nx.DiGraph


def _resolve_from(module: ModuleInfo, level: int, target: str | None) -> str:
    if level == 0:
        return target or ""
    pkg = module.name.split(".") if module.is_package else module.name.split(".")[:-1]
    if level > 1:
        pkg = pkg[: len(pkg) - (level - 1)]
    return ".".join([*pkg, *([target] if target else [])])


def _call_name(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _radon_complexities(source: str) -> dict[tuple[str, int], int]:
    out: dict[tuple[str, int], int] = {}

    def add(block) -> None:
        out[(block.name, block.lineno)] = block.complexity

    try:
        for b in cc_visit(source):
            if hasattr(b, "methods"):
                for m in b.methods:
                    add(m)
            else:
                add(b)
    except Exception:  # синтаксично некоректний або незвичний код
        pass
    return out


def _match_cc(cc_map: dict[tuple[str, int], int], name: str, lines: Iterable[int]) -> int:
    for ln in lines:
        if (name, ln) in cc_map:
            return cc_map[(name, ln)]
    return 1


def collect_model(root: Path) -> SystemModel:
    root = Path(root)
    functions: dict[str, FuncInfo] = {}
    modules: dict[str, ModuleInfo] = {}

    for path in iter_source_files(root):
        rel = path.relative_to(root)
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (SyntaxError, UnicodeDecodeError):
            continue
        mname = module_name(rel)
        minfo = ModuleInfo(mname, rel.as_posix(), path.name == "__init__.py")
        modules[mname] = minfo
        cc_map = _radon_complexities(source)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    minfo.imports[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
                    minfo.imported_modules.add(a.name)
            elif isinstance(node, ast.ImportFrom):
                base = _resolve_from(minfo, node.level, node.module)
                if base:
                    minfo.imported_modules.add(base)
                for a in node.names:
                    full = f"{base}.{a.name}" if base else a.name
                    minfo.imports[a.asname or a.name] = full
                    minfo.imported_modules.add(full)

        def visit_defs(body, cls: str | None) -> None:
            for n in body:
                if isinstance(n, ast.ClassDef) and cls is None:
                    minfo.classes.add(n.name)
                    visit_defs(n.body, n.name)
                elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    start = min([n.lineno, *[d.lineno for d in n.decorator_list]])
                    q = f"{mname}.{cls + '.' if cls else ''}{n.name}"
                    calls = []
                    for sub in ast.walk(n):
                        if isinstance(sub, ast.Call):
                            nm = _call_name(sub.func)
                            if nm:
                                calls.append(nm)
                    functions[q] = FuncInfo(
                        qualname=q, module=mname, file=rel.as_posix(), start=start,
                        end=n.end_lineno or n.lineno,
                        cc=_match_cc(cc_map, n.name, range(n.lineno - 3, n.lineno + 4)),
                        cls=cls, calls=calls,
                    )

        visit_defs(tree.body, None)

    return SystemModel(
        functions=functions,
        modules=modules,
        import_graph=build_import_graph(modules),
        call_graph=build_call_graph(functions, modules),
    )


def build_import_graph(modules: dict[str, ModuleInfo]) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(modules)
    for m, info in modules.items():
        for imp in info.imported_modules:
            # найдовший префікс, що є модулем проєкту
            parts = imp.split(".")
            for k in range(len(parts), 0, -1):
                cand = ".".join(parts[:k])
                if cand in modules:
                    if cand != m:
                        g.add_edge(m, cand)
                    break
    return g


def build_call_graph(functions: dict[str, FuncInfo], modules: dict[str, ModuleInfo]) -> nx.DiGraph:
    """Наближений граф викликів: ребро «викликач → викликаний»."""
    g = nx.DiGraph()
    g.add_nodes_from(functions)
    top: dict[str, dict[str, str]] = defaultdict(dict)
    methods: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for q, f in functions.items():
        if f.cls:
            methods[(f.module, f.cls)][q.rsplit(".", 1)[1]] = q
        else:
            top[f.module][q.rsplit(".", 1)[1]] = q

    def resolve(raw: str, f: FuncInfo) -> str | None:
        mod = modules[f.module]
        parts = raw.split(".")
        if parts[0] == "self" and f.cls and len(parts) == 2:
            return methods[(f.module, f.cls)].get(parts[1])
        if len(parts) == 1:
            name = parts[0]
            if name in top[f.module]:
                return top[f.module][name]
            if name in mod.classes:
                return methods[(f.module, name)].get("__init__")
            full = mod.imports.get(name)
            if full in functions:
                return full
            if full:  # імпортований клас
                owner, _, cname = full.rpartition(".")
                return methods.get((owner, cname), {}).get("__init__")
            return None
        head, rest = parts[0], parts[1:]
        full = mod.imports.get(head)
        if full:
            cand = ".".join([full, *rest])
            if cand in functions:
                return cand
        if len(parts) == 2 and (f.module, head) in methods:
            return methods[(f.module, head)].get(parts[1])
        return None

    for q, f in functions.items():
        for raw in f.calls:
            tgt = resolve(raw, f)
            if tgt and tgt != q:
                g.add_edge(q, tgt)
    return g


def blast_radius(call_graph: nx.DiGraph, symbol: str) -> float:
    """r ∈ [0,1]: частка інших функцій проєкту, що (транзитивно) викликають symbol."""
    n = call_graph.number_of_nodes()
    if n <= 1 or symbol not in call_graph:
        return 0.0
    return len(nx.ancestors(call_graph, symbol)) / (n - 1)


# ---------------------------------------------------------------- покриття й історія Git

def run_coverage(root: Path, timeout: float = 300) -> dict | None:
    """Запускає тести проєкту під coverage.py; повертає JSON-звіт або None."""
    root = Path(root)
    with tempfile.TemporaryDirectory(prefix="reeng-cov-") as td:
        data = Path(td) / "cov.data"
        out = Path(td) / "cov.json"
        env = project_env(root)
        r = run_cmd(
            [sys.executable, "-m", "coverage", "run", f"--data-file={data}", "--source=.",
             "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:langsmith_plugin"],
            root, timeout, env=env,
        )
        if r.timed_out or not data.exists():
            return None
        r2 = run_cmd(
            [sys.executable, "-m", "coverage", "json", f"--data-file={data}", "-o", str(out)],
            root, 60, env=env,
        )
        if r2.returncode != 0 or not out.exists():
            return None
        return json.loads(out.read_text(encoding="utf-8"))


def coverage_of(cov: dict | None, f: FuncInfo) -> float | None:
    """Частка виконаних виконуваних рядків функції; None, якщо даних немає."""
    if not cov:
        return None
    for key, data in cov.get("files", {}).items():
        if Path(key).as_posix().endswith(f.file):
            executed = set(data.get("executed_lines", []))
            missing = set(data.get("missing_lines", []))
            rng = range(f.start, f.end + 1)
            ex = sum(1 for ln in rng if ln in executed)
            tot = ex + sum(1 for ln in rng if ln in missing)
            return 1.0 if tot == 0 else ex / tot
    return None


def git_churn(root: Path, max_commits: int = 1000) -> dict[str, int]:
    """Кількість комітів, що змінювали файл (PyDriller). Порожній словник, якщо це не репозиторій."""
    try:
        from pydriller import Repository

        counts: Counter[str] = Counter()
        for i, commit in enumerate(Repository(str(root)).traverse_commits()):
            if i >= max_commits:
                break
            for m in commit.modified_files:
                p = m.new_path or m.old_path
                if p:
                    counts[Path(p).as_posix()] += 1
        return dict(counts)
    except Exception:
        return {}


# ---------------------------------------------------------------- ризик і кандидати

@dataclass(frozen=True)
class RiskWeights:
    """Ваги апріорного ризику (початкові значення; підлягають налаштуванню в експерименті)."""

    coverage: float = 0.40
    radius: float = 0.35
    complexity: float = 0.25
    cc_cap: int = 30


def prior_risk(coverage: float | None, radius: float, cc: int, w: RiskWeights = RiskWeights()) -> float:
    """rho = w_cov·(1−покриття) + w_r·радіус + w_cc·min(1, cc/cc_cap); невідоме покриття = 0."""
    cov = 0.0 if coverage is None else coverage
    rho = w.coverage * (1 - cov) + w.radius * radius + w.complexity * min(1.0, cc / w.cc_cap)
    return max(0.0, min(1.0, rho))


def proxy_issues(model: SystemModel, threshold: int = 10, minutes_per_point: float = 5.0) -> list[Issue]:
    """Локальний замінник зауважень Sonar: функції зі складністю понад поріг.

    Це наближення для офлайн-запуску й тестів, а не заміна SonarQube Cloud.
    """
    out = []
    for q, f in sorted(model.functions.items()):
        if f.cc > threshold:
            out.append(Issue(
                key=f"proxy:{q}", rule="proxy:cyclomatic-complexity", file=f.file, line=f.start,
                end_line=f.end, message=f"Цикломатична складність {f.cc} перевищує {threshold}",
                effort_min=(f.cc - threshold) * minutes_per_point,
            ))
    return out


def enclosing_function(model: SystemModel, file: str, line: int) -> FuncInfo | None:
    best: FuncInfo | None = None
    for f in model.functions.values():
        if f.file == file and f.start <= line <= f.end:
            if best is None or (f.end - f.start) < (best.end - best.start):
                best = f
    return best


def estimate_cost(loc: int) -> float:
    """c_i: орієнтовна вартість зміни, тис. токенів (початкова оцінка)."""
    return round(1.0 + loc / 50.0, 3)


def estimate_attention(loc: int) -> float:
    """a_i: очікувані рядки diff для перегляду людиною (початкова оцінка)."""
    return round(max(4.0, 0.6 * loc), 1)


def build_candidates(
    model: SystemModel,
    issues: list[Issue],
    coverage: dict | None = None,
    churn: dict[str, int] | None = None,
    *,
    kind: str = "refactor",
    weights: RiskWeights = RiskWeights(),
) -> list[Candidate]:
    """Групує зауваження за функціями й обчислює B_i, rho_i, c_i, a_i, r_i."""
    by_func: dict[str, list[Issue]] = defaultdict(list)
    for iss in issues:
        if iss.line is None:
            continue
        f = enclosing_function(model, iss.file, iss.line)
        if f is not None:
            by_func[f.qualname].append(iss)
    out: list[Candidate] = []
    for q, iss in sorted(by_func.items()):
        f = model.functions[q]
        loc = f.end - f.start + 1
        radius = blast_radius(model.call_graph, q)
        rho = prior_risk(coverage_of(coverage, f), radius, f.cc, weights)
        out.append(Candidate(
            id=re.sub(r"\W+", "_", q), file=f.file, symbol=q, start=f.start, end=f.end,
            issues=iss, benefit=float(sum(i.effort_min for i in iss)), prior_risk=rho,
            cost=estimate_cost(loc), attention=estimate_attention(loc), radius=radius,
            kind=kind,  # type: ignore[arg-type]
        ))
    return out


def total_debt(issues: Iterable[Issue]) -> float:
    return float(sum(i.effort_min for i in issues))

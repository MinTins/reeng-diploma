"""Мутаційна перевірка достатності тестів у ділянці зміни (тестова страховка, розділ 2.5).

Власний легкий бекенд на AST: мутанти створюються лише всередині заданих рядків.
Інтерфейс ``MutationBackend`` дозволяє підключити Cosmic Ray / mutmut для порівняння.
"""

from __future__ import annotations

import ast
import copy
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Protocol, Sequence

from .models import Region
from .testrun import run_pytest


@dataclass(frozen=True)
class Mutant:
    id: str
    operator: str
    line: int
    description: str
    source: str  # повний текст мутованого файлу


@dataclass
class MutationResult:
    total: int
    killed: int
    survived: int
    survivors: list[Mutant] = field(default_factory=list)
    score: float | None = None  # killed/total; None — немає мутантів або базові тести не проходять
    baseline_ok: bool = True
    note: str = ""


class MutationBackend(Protocol):
    def score(self, root: Path, region: Region, test_args: Sequence[str] = ()) -> MutationResult: ...


# ----------------------------------------------------------------- оператори мутації

_BINOP: dict[type, list[type]] = {
    ast.Add: [ast.Sub], ast.Sub: [ast.Add], ast.Mult: [ast.Add], ast.Div: [ast.Mult],
    ast.FloorDiv: [ast.Mult], ast.Mod: [ast.Mult], ast.Pow: [ast.Mult],
}
_CMP: dict[type, list[type]] = {
    ast.Eq: [ast.NotEq], ast.NotEq: [ast.Eq], ast.Lt: [ast.LtE, ast.GtE], ast.LtE: [ast.Lt],
    ast.Gt: [ast.GtE, ast.LtE], ast.GtE: [ast.Gt], ast.In: [ast.NotIn], ast.NotIn: [ast.In],
    ast.Is: [ast.IsNot], ast.IsNot: [ast.Is],
}
_SYM = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//", ast.Mod: "%",
    ast.Pow: "**", ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">",
    ast.GtE: ">=", ast.In: "in", ast.NotIn: "not in", ast.Is: "is", ast.IsNot: "is not",
    ast.And: "and", ast.Or: "or",
}

Site = tuple[ast.AST | None, str | None, int | None]  # (батьківський вузол, поле, індекс у списку)


def _dfs(tree: ast.AST) -> list[tuple[Site, ast.AST]]:
    out: list[tuple[Site, ast.AST]] = []

    def rec(site: Site, node: ast.AST) -> None:
        out.append((site, node))
        for fname, value in ast.iter_fields(node):
            if isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, ast.AST):
                        rec((node, fname, i), item)
            elif isinstance(value, ast.AST):
                rec((node, fname, None), value)

    rec((None, None, None), tree)
    return out


def _set(site: Site, new: ast.AST) -> None:
    parent, fname, idx = site
    assert parent is not None and fname is not None
    if idx is None:
        setattr(parent, fname, new)
    else:
        getattr(parent, fname)[idx] = new


Operation = Callable[[Site, ast.AST], None]


def _operators(site: Site, node: ast.AST) -> Iterator[tuple[str, str, Operation]]:
    parent, fname, _ = site
    if isinstance(node, (ast.BinOp, ast.AugAssign)):
        for new in _BINOP.get(type(node.op), []):
            yield ("arith", f"{_SYM[type(node.op)]} → {_SYM[new]}",
                   lambda s, n, new=new: setattr(n, "op", new()))
    elif isinstance(node, ast.Compare):
        for i, op in enumerate(node.ops):
            for new in _CMP.get(type(op), []):
                yield ("compare", f"{_SYM[type(op)]} → {_SYM[new]}",
                       lambda s, n, i=i, new=new: n.ops.__setitem__(i, new()))
    elif isinstance(node, ast.BoolOp):
        new = ast.Or if isinstance(node.op, ast.And) else ast.And
        yield ("boolean", f"{_SYM[type(node.op)]} → {_SYM[new]}", lambda s, n, new=new: setattr(n, "op", new()))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        yield ("not-removal", "not x → x", lambda s, n: _set(s, n.operand))
    elif isinstance(node, (ast.If, ast.IfExp, ast.While)):
        yield ("negate-condition", "if c → if not c",
               lambda s, n: setattr(n, "test", ast.UnaryOp(op=ast.Not(), operand=n.test)))
    elif isinstance(node, ast.Return) and node.value is not None and not (
        isinstance(node.value, ast.Constant) and node.value.value is None
    ):
        yield ("return-none", "return x → return None", lambda s, n: setattr(n, "value", ast.Constant(value=None)))
    elif isinstance(node, ast.Constant):
        if isinstance(parent, (ast.Expr, ast.JoinedStr, ast.FormattedValue)) or fname in ("annotation", "returns"):
            return
        v = node.value
        if isinstance(v, bool):
            yield ("constant", f"{v} → {not v}", lambda s, n: setattr(n, "value", not n.value))
        elif isinstance(v, (int, float)):
            yield ("constant", f"{v} → {v + 1}", lambda s, n: setattr(n, "value", n.value + 1))
        elif isinstance(v, str):
            yield ("constant", "строка → інша строка", lambda s, n: setattr(n, "value", n.value + "_mut"))


def generate_mutants(source: str, start: int, end: int, *, max_mutants: int = 40, seed: int = 0) -> list[Mutant]:
    """Мутанти лише для вузлів, що починаються в рядках start..end. Детерміновано."""
    tree = ast.parse(source)
    nodes = _dfs(tree)
    sites: list[tuple[int, str, str]] = []  # (індекс вузла, оператор, опис)
    for idx, (site, node) in enumerate(nodes):
        ln = getattr(node, "lineno", None)
        if ln is None or not (start <= ln <= end):
            continue
        for op_name, desc, _ in _operators(site, node):
            sites.append((idx, op_name, desc))
    if len(sites) > max_mutants:
        rng = random.Random(seed)
        sites = sorted(rng.sample(sites, max_mutants), key=lambda s: (s[0], s[1], s[2]))
    out: list[Mutant] = []
    for k, (idx, op_name, desc) in enumerate(sites):
        copy_tree = copy.deepcopy(tree)
        site, node = _dfs(copy_tree)[idx]
        # знаходимо ту саму операцію за назвою й описом
        for name2, desc2, apply in _operators(site, node):
            if name2 == op_name and desc2 == desc:
                apply(site, node)
                break
        ast.fix_missing_locations(copy_tree)
        out.append(Mutant(
            id=f"m{k:03d}", operator=op_name, line=getattr(node, "lineno", start),
            description=desc, source=ast.unparse(copy_tree) + "\n",
        ))
    return out


class AstMutationBackend:
    """Мутаційний аналіз у ділянці зміни: killed / total серед мутантів у рядках ділянки."""

    def __init__(self, max_mutants: int = 30, seed: int = 0, timeout: float = 60):
        self.max_mutants = max_mutants
        self.seed = seed
        self.timeout = timeout

    def score(self, root: Path, region: Region, test_args: Sequence[str] = ()) -> MutationResult:
        root = Path(root)
        path = root / region.file
        original = path.read_text(encoding="utf-8")
        base = run_pytest(root, test_args, extra=["-x"], timeout=self.timeout * 2)
        if not base.ok or base.timed_out:
            return MutationResult(0, 0, 0, [], None, False, "базові тести не проходять")
        mutants = generate_mutants(original, region.start, region.end,
                                   max_mutants=self.max_mutants, seed=self.seed)
        if not mutants:
            return MutationResult(0, 0, 0, [], None, True, "у ділянці немає мутовних вузлів")
        survivors: list[Mutant] = []
        killed = 0
        try:
            for m in mutants:
                path.write_text(m.source, encoding="utf-8")
                run = run_pytest(root, test_args, extra=["-x"], timeout=self.timeout)
                if run.ok and not run.timed_out:
                    survivors.append(m)
                else:
                    killed += 1  # падіння тесту або зависання вважаємо виявленням мутанта
        finally:
            path.write_text(original, encoding="utf-8")
        total = len(mutants)
        return MutationResult(total, killed, len(survivors), survivors, killed / total, True)

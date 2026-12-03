"""Драйвер диференційного тестування (запускається окремим процесом).

Режим ``record`` виконується в дереві СТАРОЇ версії проєкту: генерує вхідні дані
(Hypothesis, детермінований режим), викликає функцію й зберігає результати.
Режим ``replay`` виконується в дереві НОВОЇ версії: викликає ту саму функцію на тих
самих входах і порівнює результати, типи винятків та стан аргументів після виклику.

Вхідні дані будуються з анотацій типів параметрів і словника констант, зібраних із
тіла старої функції (граничні значення на кшталт ``qty >= 10`` потрапляють у вибірку).
Окрім випадкової вибірки виконується детермінована «гранична фаза»: кожна зібрана константа
(та її сусіди ±1) підставляється по черзі в кожен параметр (решта — прості й типові значення),
а також перевіряється проріджений добуток граничних значень усіх параметрів.
Так односточкові розбіжності на межі (``n >= 100`` проти ``n > 100``) виявляються без везіння.
"""

from __future__ import annotations

import ast
import copy
import importlib
import inspect
import json
import math
import pickle
import string
import sys
import textwrap
import typing
from types import UnionType

MARK = "REENG_JSON:"


class Unsupported(Exception):
    pass


def emit(obj: dict) -> None:
    print(MARK + json.dumps(obj, ensure_ascii=False))


def harvest(func) -> dict[str, list]:
    """Константи з тіла функції: числа (з сусідами ±1) і строки."""
    nums: set[float] = set()
    strs: set[str] = set()
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    except (OSError, TypeError, SyntaxError):
        return {"ints": [], "floats": [], "strs": []}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
            if isinstance(node.value, (int, float)):
                nums.add(node.value)
            elif isinstance(node.value, str) and len(node.value) <= 20:
                strs.add(node.value)
    ints, floats = set(), set()
    for c in nums:
        for d in (-1, 0, 1):
            floats.add(float(c + d))
            if float(c + d).is_integer():
                ints.add(int(c + d))
    return {"ints": sorted(ints)[:40], "floats": sorted(floats)[:40], "strs": sorted(strs)[:20]}


def strategy_for(tp, pools):
    from hypothesis import strategies as st

    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if tp is bool:
        return st.booleans()
    if tp is int:
        parts = [st.integers(-20, 20), st.integers(-10_000, 10_000)]
        if pools["ints"]:
            parts.insert(0, st.sampled_from(pools["ints"]))
        return st.one_of(*parts)
    if tp is float:
        base = dict(allow_nan=False, allow_infinity=False)
        parts = [st.floats(-100, 100, **base), st.floats(-10_000, 10_000, **base)]
        if pools["floats"]:
            parts.insert(0, st.sampled_from(pools["floats"]))
        return st.one_of(*parts)
    if tp is str:
        parts = [st.text(alphabet=string.ascii_letters + string.digits + " ", max_size=8)]
        parts.insert(0, st.sampled_from(["", *pools["strs"]]))
        return st.one_of(*parts)
    if tp is bytes:
        return st.binary(max_size=8)
    if tp is type(None):
        return st.none()
    if origin is typing.Literal:
        return st.sampled_from(list(args))
    if origin is typing.Union or origin is UnionType:
        return st.one_of(*[strategy_for(a, pools) for a in args])
    if origin in (list, typing.Sequence) or (origin is not None and getattr(origin, "__name__", "") == "Sequence"):
        if len(args) != 1:
            raise Unsupported("список без типу елемента")
        return st.lists(strategy_for(args[0], pools), max_size=6)
    if origin in (set, frozenset):
        if len(args) != 1:
            raise Unsupported("множина без типу елемента")
        return st.sets(strategy_for(args[0], pools), max_size=5)
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return st.lists(strategy_for(args[0], pools), max_size=5).map(tuple)
        return st.tuples(*[strategy_for(a, pools) for a in args])
    if origin is dict:
        if len(args) != 2:
            raise Unsupported("словник без типів ключа й значення")
        return st.dictionaries(strategy_for(args[0], pools), strategy_for(args[1], pools), max_size=4)
    raise Unsupported(f"тип {tp!r} не підтримується")


def simple_value(tp):
    """Найпростіше значення типу tp (для граничної фази); Unsupported, якщо тип невідомий."""
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if tp is bool:
        return False
    if tp is int:
        return 0
    if tp is float:
        return 0.0
    if tp is str:
        return ""
    if tp is bytes:
        return b""
    if tp is type(None):
        return None
    if origin is typing.Literal:
        return args[0]
    if origin is typing.Union or origin is UnionType:
        return simple_value(args[0])
    if origin in (list, typing.Sequence) or (origin is not None and getattr(origin, "__name__", "") == "Sequence"):
        return []
    if origin is set:
        return set()
    if origin is frozenset:
        return frozenset()
    if origin is tuple:
        return () if (len(args) == 2 and args[1] is Ellipsis) else tuple(simple_value(a) for a in args)
    if origin is dict:
        return {}
    raise Unsupported(f"тип {tp!r} не підтримується")


def typical_value(tp):
    """«Типове» значення: не нульове, щоб рання гілка на зразок ``price <= 0`` не ховала логіку."""
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if tp is bool:
        return True
    if tp is int:
        return 1
    if tp is float:
        return 1.0
    if tp is str:
        return "a"
    if origin is typing.Union or origin is UnionType:
        return typical_value(args[0])
    return simple_value(tp)


def boundary_values(tp, pools) -> list:
    """Значення, які варто перевірити на межах для параметра типу tp."""
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if tp is bool:
        return [False, True]
    if tp is int:
        return list(pools["ints"])
    if tp is float:
        return list(pools["floats"])
    if tp is str:
        return list(pools["strs"])
    if origin is typing.Literal:
        return list(args)
    if origin is typing.Union or origin is UnionType:
        out: list = []
        for a in args:
            out.extend([None] if a is type(None) else boundary_values(a, pools))
        return out
    return []


def boundary_cases(types: list, pools, limit: int = 300) -> list[tuple]:
    """Детермінована гранична фаза.

    А) по одному параметру на граничному значенні, решта — «прості» (0, "", False) або «типові»
       (1, "a", True) значення; Б) декартів добуток граничних значень усіх параметрів
       (рівномірно проріджений, якщо він більший за ліміт).
    """
    try:
        simple = [simple_value(t) for t in types]
        typical = [typical_value(t) for t in types]
    except Unsupported:
        return []
    cases: list[tuple] = []
    seen: set[str] = set()

    def add(args: tuple) -> None:
        key = repr(args)
        if key not in seen:
            seen.add(key)
            cases.append(args)

    for base in (simple, typical):
        for i, tp in enumerate(types):
            for v in boundary_values(tp, pools):
                add(tuple(copy.deepcopy(v) if j == i else copy.deepcopy(base[j]) for j in range(len(types))))
    per_param: list[list] = []
    for i, tp in enumerate(types):
        vals: list = []
        for v in [simple[i], typical[i], *boundary_values(tp, pools)]:
            if repr(v) not in {repr(w) for w in vals}:
                vals.append(v)
        per_param.append(vals)
    total = 1
    for vals in per_param:
        total *= len(vals)
    room = max(0, limit - len(cases))
    if room and types:
        indices = range(total) if total <= room else (j * total // room for j in range(room))
        for idx in indices:  # індекс → комбінація (змішана система числення), без перебору всього добутку
            combo, rem = [], idx
            for vals in reversed(per_param):
                rem, r = divmod(rem, len(vals))
                combo.append(vals[r])
            add(tuple(copy.deepcopy(c) for c in reversed(combo)))
    return cases[:limit]


def equal(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            return False
        if math.isnan(fa) and math.isnan(fb):
            return True
        return fa == fb or math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    return a == b


def call(func, args):
    try:
        return ("ret", func(*args))
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:  # noqa: BLE001 — порівнюємо типи винятків
        return ("exc", type(e).__name__)


def load(module: str, name: str):
    return getattr(importlib.import_module(module), name)


def record(module: str, name: str, n: int, out_path: str) -> None:
    func = load(module, name)
    if not inspect.isfunction(func):
        return emit({"status": "na", "reason": "ціль не є простою функцією"})
    try:
        hints = typing.get_type_hints(func)
    except Exception as e:  # noqa: BLE001
        return emit({"status": "na", "reason": f"не вдалося розв'язати анотації: {e}"})
    pools = harvest(func)
    strats, types = [], []
    for pname, p in inspect.signature(func).parameters.items():
        if p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            return emit({"status": "na", "reason": "параметри *args/**kwargs не підтримуються"})
        tp = hints.get(pname)
        if tp is None and p.default is not p.empty and p.default is not None:
            tp = type(p.default)
        if tp is None:
            return emit({"status": "na", "reason": f"параметр «{pname}» без анотації типу"})
        try:
            strats.append(strategy_for(tp, pools))
            types.append(tp)
        except Unsupported as e:
            return emit({"status": "na", "reason": f"параметр «{pname}»: {e}"})

    from hypothesis import HealthCheck, Phase, given, settings, strategies as st

    examples: list = []
    nondeterministic = [False]

    def execute(args) -> None:
        a1, a2 = copy.deepcopy(args), copy.deepcopy(args)
        o1, o2 = call(func, a1), call(func, a2)
        if not (equal(o1, o2) and equal(a1, a2)):
            nondeterministic[0] = True
        examples.append((args, o1, a1))

    for args in boundary_cases(types, pools):
        execute(args)

    @settings(max_examples=n, derandomize=True, database=None, deadline=None,
              suppress_health_check=list(HealthCheck), phases=[Phase.generate])
    @given(st.tuples(*strats) if strats else st.just(()))
    def run(args):
        execute(args)

    run()
    if nondeterministic[0]:
        return emit({"status": "na", "reason": "функція недетермінована (різні результати на однакових входах)"})
    try:
        blob = pickle.dumps(examples)
    except Exception as e:  # noqa: BLE001
        return emit({"status": "na", "reason": f"результати не серіалізуються: {e}"})
    with open(out_path, "wb") as fh:
        fh.write(blob)
    emit({"status": "recorded", "examples": len(examples)})


def replay(module: str, name: str, in_path: str) -> None:
    try:
        func = load(module, name)
    except (ImportError, AttributeError) as e:
        return emit({"status": "error", "reason": f"функція недоступна в новій версії: {e}"})
    with open(in_path, "rb") as fh:
        examples = pickle.load(fh)
    mismatches = []
    for args, old_out, old_args_after in examples:
        a = copy.deepcopy(args)
        out = call(func, a)
        if not (equal(out, old_out) and equal(a, old_args_after)):
            if len(mismatches) < 5:
                mismatches.append({"args": repr(args)[:200], "old": repr(old_out)[:200], "new": repr(out)[:200]})
            else:
                mismatches.append({})
    status = "mismatch" if mismatches else "ok"
    emit({"status": status, "examples": len(examples), "mismatches": [m for m in mismatches if m],
          "mismatch_count": len(mismatches)})


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "record":
        record(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    elif mode == "replay":
        replay(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(f"невідомий режим {mode}")

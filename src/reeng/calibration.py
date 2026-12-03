"""Калібрування індексу довіри та метрики якості оцінки (H2): AUROC, оцінка Браєра.

Калібрування — масштабування Платта на логіті; крос-валідація розбиває дані ЗА ПРОЄКТАМИ,
щоб оцінка не підглядала в той самий проєкт, на якому калібрувалась.
"""

from __future__ import annotations

from typing import Hashable, Sequence

from .trust import sigmoid


def auroc(scores: Sequence[float], labels: Sequence[int | bool]) -> float:
    """Імовірність того, що випадковий позитив має вищий бал, ніж випадковий негатив (нічия = ½)."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        raise ValueError("для AUROC потрібні обидва класи")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    r_pos = sum(r for r, y in zip(ranks, labels) if y)
    n_pos, n_neg = len(pos), len(neg)
    return (r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def brier(probs: Sequence[float], labels: Sequence[int | bool]) -> float:
    return sum((p - float(y)) ** 2 for p, y in zip(probs, labels)) / len(probs)


def fit_platt(logits: Sequence[float], labels: Sequence[int | bool], l2: float = 1e-3, iters: int = 100):
    """Параметри (a, c) моделі p = σ(a·z + c); метод Ньютона з L2-регуляризацією до (1, 0)."""
    a, c = 1.0, 0.0
    for _ in range(iters):
        ga = gc = haa = hac = hcc = 0.0
        for z, y in zip(logits, labels):
            p = sigmoid(a * z + c)
            w = p * (1.0 - p)
            ga += (p - y) * z
            gc += p - y
            haa += w * z * z
            hac += w * z
            hcc += w
        ga += l2 * (a - 1.0)
        gc += l2 * c
        haa += l2
        hcc += l2
        det = haa * hcc - hac * hac
        if abs(det) < 1e-12:
            break
        da = (hcc * ga - hac * gc) / det
        dc = (-hac * ga + haa * gc) / det
        a, c = a - da, c - dc
        if abs(da) + abs(dc) < 1e-9:
            break
    return a, c


def group_folds(groups: Sequence[Hashable], k: int) -> list[list[int]]:
    """Розбиття індексів на k частин так, що всі приклади одного проєкту потрапляють в одну частину."""
    uniq = sorted({g for g in groups}, key=str)
    k = max(2, min(k, len(uniq)))
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    folds: list[list[int]] = [[] for _ in range(k)]
    for idx, g in enumerate(groups):
        folds[fold_of[g]].append(idx)
    return folds


def cross_val_calibrated(
    logits: Sequence[float], labels: Sequence[int | bool], groups: Sequence[Hashable], k: int = 5
) -> list[float]:
    """Позафолдові відкалібровані ймовірності (калібрування навчається без проєкту-тесту)."""
    out = [0.0] * len(logits)
    for test_idx in group_folds(groups, k):
        test = set(test_idx)
        train = [i for i in range(len(logits)) if i not in test]
        a, c = fit_platt([logits[i] for i in train], [labels[i] for i in train])
        for i in test_idx:
            out[i] = sigmoid(a * logits[i] + c)
    return out

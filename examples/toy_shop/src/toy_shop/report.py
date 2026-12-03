"""Звіти за замовленнями."""

from toy_shop.pricing import order_total


def summarize(prices):
    """Підсумок за списком цін: кількість, сума, середнє, мінімум і максимум."""
    count = 0
    total = 0.0
    for p in prices:
        count += 1
        total += p
    if count == 0:
        avg = 0.0
    else:
        avg = total / count
    lo = None
    hi = None
    for p in prices:
        if lo is None or p < lo:
            lo = p
        if hi is None or p > hi:
            hi = p
    return {"count": count, "total": round(total, 2), "avg": round(avg, 2), "min": lo, "max": hi}


def render_report(orders: list[dict]) -> str:
    """Короткий текстовий звіт: сума кожного замовлення та загальна статистика."""
    totals = [
        order_total(o["items"], o["loyalty"], o["weight"], o["zone"], o["express"]) for o in orders
    ]
    s = summarize(totals)
    return f"замовлень: {s['count']}; сума: {s['total']}; середнє: {s['avg']}"

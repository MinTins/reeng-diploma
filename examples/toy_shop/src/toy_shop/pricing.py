"""Ціноутворення: доставка, знижки, сума замовлення."""


def shipping_cost(weight: float, zone: str, express: bool) -> float:
    """Вартість доставки за вагою, зоною й терміновістю."""
    if weight <= 0:
        return 0.0
    if zone == "UA":
        if weight <= 1:
            base = 3.0
        elif weight <= 5:
            base = 5.0
        else:
            base = 8.0
    elif zone == "EU":
        if weight <= 1:
            base = 9.0
        elif weight <= 5:
            base = 14.0
        else:
            base = 20.0
    else:
        if weight <= 1:
            base = 15.0
        elif weight <= 5:
            base = 25.0
        else:
            base = 40.0
    if express:
        base = base * 1.5
    return round(base, 2)


def apply_discount(price: float, qty: int, loyalty: int) -> float:
    """Сума позиції зі знижкою за кількістю та лояльністю."""
    if price <= 0 or qty <= 0:
        return 0.0
    total = price * qty
    if qty >= 10:
        if loyalty >= 3:
            rate = 0.15
        else:
            rate = 0.10
    elif qty >= 5:
        if loyalty >= 3:
            rate = 0.08
        else:
            rate = 0.05
    else:
        if loyalty >= 3:
            rate = 0.03
        else:
            rate = 0.0
    return round(total * (1 - rate), 2)


def order_total(items: list[tuple[float, int]], loyalty: int, weight: float, zone: str, express: bool) -> float:
    """Підсумок замовлення: позиції зі знижками плюс доставка."""
    total = 0.0
    for price, qty in items:
        total += apply_discount(price, qty, loyalty)
    return round(total + shipping_cost(weight, zone, express), 2)

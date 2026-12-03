import pytest

from toy_shop.pricing import apply_discount, order_total, shipping_cost


@pytest.mark.parametrize(
    "weight, zone, express, expected",
    [
        (0, "UA", False, 0.0),
        (-3, "EU", True, 0.0),
        (1, "UA", False, 3.0),
        (3, "UA", False, 5.0),
        (7, "UA", False, 8.0),
        (1, "EU", False, 9.0),
        (5, "EU", False, 14.0),
        (6, "EU", False, 20.0),
        (0.5, "US", False, 15.0),
        (5, "US", False, 25.0),
        (9, "US", False, 40.0),
        (1, "UA", True, 4.5),
        (6, "EU", True, 30.0),
    ],
)
def test_shipping_cost_table(weight, zone, express, expected):
    assert shipping_cost(weight, zone, express) == expected


# Для apply_discount навмисно лише кілька «щасливих» випадків: граничні значення не перевіряються.
def test_apply_discount_basic():
    assert apply_discount(100.0, 1, 0) == 100.0
    assert apply_discount(10.0, 20, 0) == 180.0
    assert apply_discount(10.0, 6, 0) == 57.0
    assert apply_discount(0.0, 3, 0) == 0.0


def test_order_total():
    assert order_total([(100.0, 1)], 0, 1, "UA", False) == 103.0

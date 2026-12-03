from toy_shop.report import render_report, summarize


def test_summarize_basic():
    assert summarize([10.0, 20.0, 30.0]) == {"count": 3, "total": 60.0, "avg": 20.0, "min": 10.0, "max": 30.0}


def test_render_report():
    orders = [{"items": [(100.0, 1)], "loyalty": 0, "weight": 1, "zone": "UA", "express": False}]
    assert render_report(orders) == "замовлень: 1; сума: 103.0; середнє: 103.0"

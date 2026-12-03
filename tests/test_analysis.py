from pathlib import Path

import pytest

from conftest import TOY, init_git
from reeng.analysis import (
    RiskWeights, blast_radius, build_candidates, collect_model, coverage_of, git_churn,
    is_test_file, module_name, prior_risk, proxy_issues, run_coverage,
)


def test_module_name_src_layout_and_package():
    assert module_name(Path("src/toy_shop/pricing.py")) == "toy_shop.pricing"
    assert module_name(Path("src/toy_shop/__init__.py")) == "toy_shop"
    assert module_name(Path("pkg/a.py")) == "pkg.a"


def test_is_test_file():
    assert is_test_file(Path("tests/test_x.py"))
    assert is_test_file(Path("pkg/test_x.py"))
    assert is_test_file(Path("pkg/conftest.py"))
    assert not is_test_file(Path("src/pkg/testing_tools.py"))


def test_collect_model_toy():
    m = collect_model(TOY)
    assert set(m.functions) == {
        "toy_shop.pricing.shipping_cost", "toy_shop.pricing.apply_discount", "toy_shop.pricing.order_total",
        "toy_shop.report.summarize", "toy_shop.report.render_report",
    }
    assert m.functions["toy_shop.pricing.shipping_cost"].cc == 11
    assert m.functions["toy_shop.pricing.apply_discount"].cc == 8
    assert m.functions["toy_shop.pricing.order_total"].cc == 2
    assert set(m.call_graph.edges()) == {
        ("toy_shop.pricing.order_total", "toy_shop.pricing.apply_discount"),
        ("toy_shop.pricing.order_total", "toy_shop.pricing.shipping_cost"),
        ("toy_shop.report.render_report", "toy_shop.pricing.order_total"),
        ("toy_shop.report.render_report", "toy_shop.report.summarize"),
    }
    assert set(m.import_graph.edges()) == {("toy_shop.report", "toy_shop.pricing")}


def test_blast_radius_toy():
    g = collect_model(TOY).call_graph
    assert blast_radius(g, "toy_shop.pricing.shipping_cost") == pytest.approx(0.5)  # order_total, render_report
    assert blast_radius(g, "toy_shop.report.summarize") == pytest.approx(0.25)
    assert blast_radius(g, "toy_shop.report.render_report") == 0.0
    assert blast_radius(g, "нема.такої") == 0.0


def test_relative_imports_methods_and_constructors(mini):
    root = mini({
        "src/pkg/__init__.py": "",
        "src/pkg/b.py": """
            def helper(x):
                return x + 1

            class Box:
                def __init__(self, v):
                    self.v = helper(v)

                def get(self):
                    return self._inner()

                def _inner(self):
                    return self.v
        """,
        "src/pkg/a.py": """
            from .b import helper, Box
            from . import b

            def run(x):
                box = Box(x)
                return helper(box.get()) + b.helper(1)
        """,
    })
    m = collect_model(root)
    edges = set(m.call_graph.edges())
    assert ("pkg.a.run", "pkg.b.helper") in edges
    assert ("pkg.a.run", "pkg.b.Box.__init__") in edges
    assert ("pkg.b.Box.__init__", "pkg.b.helper") in edges
    assert ("pkg.b.Box.get", "pkg.b.Box._inner") in edges
    assert ("pkg.a", "pkg.b") in m.import_graph.edges()


def test_coverage_of_with_fake_report():
    m = collect_model(TOY)
    f = m.functions["toy_shop.pricing.apply_discount"]
    cov = {"files": {"/x/src/toy_shop/pricing.py": {
        "executed_lines": list(range(f.start, f.start + 10)), "missing_lines": list(range(f.start + 10, f.end + 1))}}}
    value = coverage_of(cov, f)
    assert 0 < value < 1
    assert coverage_of(None, f) is None
    assert coverage_of({"files": {}}, f) is None


def test_run_coverage_and_candidates_toy(toy_copy):
    cov = run_coverage(toy_copy)
    assert cov is not None and any(k.endswith("pricing.py") for k in cov["files"])
    m = collect_model(toy_copy)
    cands = {c.symbol.rsplit(".", 1)[1]: c for c in build_candidates(m, proxy_issues(m, threshold=5), cov, {})}
    assert set(cands) == {"shipping_cost", "apply_discount", "summarize"}
    assert cands["shipping_cost"].benefit == pytest.approx(30.0)  # (11-5)*5
    assert cands["apply_discount"].prior_risk > cands["shipping_cost"].prior_risk  # покриття слабше
    assert all(0.0 <= c.prior_risk <= 1.0 for c in cands.values())
    assert cands["shipping_cost"].radius == pytest.approx(0.5)


def test_prior_risk_monotone_and_bounded():
    base = prior_risk(1.0, 0.0, 1)
    assert base == pytest.approx(0.0, abs=0.01)  # cc=1 дає лише малий внесок складності
    assert prior_risk(0.5, 0.0, 1) > base
    assert prior_risk(1.0, 0.5, 1) > base
    assert prior_risk(1.0, 0.0, 20) > base
    assert prior_risk(None, 1.0, 1000, RiskWeights()) == pytest.approx(1.0)


def test_git_churn(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "b.py").write_text("y = 1\n")
    init_git(tmp_path)
    (tmp_path / "a.py").write_text("x = 2\n")
    init_git_commit = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-am", "second"]
    import subprocess

    subprocess.run(init_git_commit, cwd=tmp_path, check=True, capture_output=True)
    churn = git_churn(tmp_path)
    assert churn["a.py"] == 2 and churn["b.py"] == 1


def test_git_churn_not_a_repo(tmp_path):
    assert git_churn(tmp_path) == {}

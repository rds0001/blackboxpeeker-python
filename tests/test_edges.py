"""Contract boundaries with independent small expectations."""

import json
from datetime import datetime, timedelta, timezone
from functools import partial

import numpy as np
import pytest

import blackboxpeeker as bp


def codes(r):
    return {entry["code"] for entry in r.diagnostics}


def test_named_defaults_and_validation():
    def model(*, v, bias=10):
        return bias - v

    f = partial(model, bias=4)
    r = bp.peek(f, {"v": 2}, {"v": 3})
    assert r.values == {"value": 2}
    assert r.attributions[0]["value"] == 1
    assert "ERR_AMBIGUOUS_CALL" in codes(bp.peek(f, [3]))
    assert "ERR_DOMAIN" in codes(bp.peek(f, {"v": 2}, {"v": 3}, domain={"v": {"type": "boolean"}}))
    assert "ERR_CONSTRAINT" in codes(bp.peek(f, {"v": 2}, constraint=lambda z: 1))
    assert "ERR_DOMAIN" in codes(bp.peek(f, {"v": 2}, {"v": 3}, background=[{"v": 4}]))


def test_discrete_and_temporal():
    opts = {"domain": {"v": {"values": [1, 3, 7]}}}
    r = bp.profile(lambda v: v**2, {"v": 3}, "v", grid=[7, 3, 5, 7], **opts)
    assert r.status == "PARTIAL"
    assert [z["value"] for z in r.profiles] == [49, 9, None]
    assert r.profiles[2]["status"] == "ERR_DOMAIN"
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    r = bp.peek(
        lambda d: (d - start).total_seconds(),
        {"d": start + timedelta(minutes=30)},
        {"d": start},
        domain={"d": {"units": "minutes", "step": 15}},
    )
    assert r.attributions[0]["value"] == 1800
    json.dumps(r.to_dict(), allow_nan=False)


def test_sequential_cache_and_immutable_design():
    calls = []

    def f(a):
        calls.append(a)
        return a + 1

    r = bp.what_if(f, {"a": 1}, [{"a": 2}, {"a": 2}], budget=3)
    assert calls == [1, 1, 2]
    assert r.evaluation_stats["cache_hits"] == 1
    assert [row["value"] for row in r.scenarios] == [3, 3]
    assert r.evaluation_stats["repeatability"] == "passed"
    assert "ERR_OUTPUT_SCHEMA" in codes(
        bp.peek(lambda a: np.ones((a, 2)), {"a": 2}, {"a": 3}, target=lambda m: m[0, 0])
    )


def test_unique_path_budget_and_complete_paths_only():
    design = {"permutations": [["a", "b"], ["a", "b"], ["b", "a"]]}
    r = bp.shapley(lambda a, b: a * b, {"a": 2, "b": 3}, {"a": 0, "b": 0}, design=design, budget=4)
    assert r.status == "PARTIAL" and r.methods["shapley"]["n_permutations"] == 2
    assert [v["value"] for v in r.attributions] == [0, 6]
    assert r.evaluation_stats["calls"] == 4


def test_local_design_edge_cases():
    train = [{"a": v, "b": v} for v in (1.0, 2.0, 3.0)]
    holdout = [{"a": v, "b": 0.0} for v in (0.0, 4.0)]
    r = bp.local_surrogate(
        lambda a, b: a + b, train[0], ridge=0, design={"train": train, "holdout": holdout}
    )
    assert {"WARN_UNSTABLE", "ERR_INSUFFICIENT_DESIGN"} <= codes(r)
    r = bp.local_surrogate(
        lambda a, b: a + b, train[0], design={"train": train, "holdout": [holdout[0]] * 2}
    )
    assert "ERR_INSUFFICIENT_DESIGN" in codes(r)
    r = bp.local_surrogate(lambda flag: flag, {"flag": True})
    assert r.status == "PARTIAL" and r.methods["lime"]["holdout_status"] == "insufficient_holdout"
    r = bp.local_surrogate(
        lambda a: a, {"a": 1.0}, constraint=lambda z: z["a"] == 1.0, n_train=4, n_holdout=2
    )
    assert "ERR_INSUFFICIENT_DESIGN" in codes(r)
    assert 0 < r.evaluation_stats["rejected"] <= 120


def test_shared_budget_both_and_finite_difference_warning():
    r = bp.peek(lambda a: 2 * a, {"a": 2.0}, {"a": 1.0}, method="both", budget=3)
    assert r.status == "PARTIAL" and r.attributions[0]["value"] == 2
    assert not r.local_surrogate and r.evaluation_stats["calls"] == 3
    r = bp.sensitivity(lambda a: abs(a), {"a": 0.0}, "a", h=0.1)
    assert "WARN_UNSTABLE" in codes(r)
    assert r.sensitivity[0]["elasticity"] is None


def test_pandas_as_argument_and_background():
    pd = pytest.importorskip("pandas")
    x = pd.DataFrame({"region": pd.Categorical(["B", "A"], categories=["A", "B"], ordered=True)})
    ref = x.copy()
    ref.iat[0, 0] = "A"

    def score(df):
        assert df.region.cat.ordered
        return float(df.iat[0, 0] == "B")

    r = bp.peek(score, x, ref, call_mode="single", features={"first": ["region", 0]})
    assert r.status == "OK", r.diagnostics
    assert r.attributions[0]["value"] == 1 and x.iat[0, 0] == "B"
    assert r.input_schema["first"]["type"] == "ordinal"
    r = bp.peek(lambda v: v, {"v": 3}, background=pd.DataFrame({"v": [1, 2]}))
    assert r.reference["baseline"] == {"value": 1.5}

"""Small analytical oracles for the public API, independent of other runtimes."""

from datetime import date
from enum import Enum
from math import exp, isfinite
import random

import numpy as np
import pytest

import blackboxpeeker as bp


def codes(result):
    return {entry["code"] for entry in result.diagnostics}


def failed(result, code):
    assert result.status == "ERROR" and code in codes(result), result
    assert not result.attributions


def close(actual, expected):
    assert isfinite(actual)
    assert abs(actual - expected) <= 1e-9 + 1e-8 * max(abs(actual), abs(expected))


def explain(result, baseline, value, effects, target="value", kind="exact"):
    assert result.status == "OK", result
    close(result.reference["baseline"][target], baseline)
    close(result.values[target], value)
    close(result.methods["shapley"]["residual"][target], 0)
    rows = [r for r in bp.as_table(result) if r["target_id"] == target]
    assert len(rows) == len(effects)
    assert {r["feature_id"] for r in rows} == set(effects)
    for row in rows:
        close(row["value"], effects[row["feature_id"]])
        close(row["baseline"], baseline)
        assert row["estimate_kind"] == kind
        # Exact results and supplied complementary paths both have no IID SE.
        assert row["se"] is None


def cost(qty, delivery):
    return 100 + 2 * qty + 10 * (delivery == "express")


ORDER = dict(qty=20, delivery="express")
BASE = dict(qty=10, delivery="standard")


def test_t01_mixed_and_what_if():
    r = bp.peek(cost, ORDER, reference=BASE)
    explain(r, 120, 150, {"qty": 20, "delivery": 10})
    assert r.schema_version == "1"
    assert r.to_dict()["status"] == "OK"
    s = bp.what_if(cost, ORDER, changes=[dict(delivery="standard")])
    assert s.status == "OK"
    assert (s.scenarios[0]["value"], s.scenarios[0]["delta"]) == (140, -10)


def test_t02_product_and_interaction():
    def product(a, b):
        return a * b

    end, origin = dict(a=2, b=3), dict(a=0, b=0)
    explain(bp.peek(product, end, reference=origin), 0, 6, {"a": 3, "b": 3})
    r = bp.interactions(product, origin, alternatives=end)
    assert r.status == "OK" and r.interactions[0]["value"] == 6
    blocked = bp.interactions(
        product, origin, alternatives=end, constraint=lambda z: z["a"] * z["b"] == 0
    )
    assert blocked.status != "OK"
    assert all(row.get("value") is None for row in blocked.interactions)


def test_t03_weighted_reference_and_duplicate_mass():
    def f(a, b):
        return a + 2 * b

    x = dict(a=4, b=3)
    bg = [dict(a=0, b=1), dict(a=2, b=0)]
    for cases, weights in [(bg, [1, 3]), (bg + bg[1:], [2, 3, 3])]:
        explain(
            bp.peek(f, x, background=cases, weights=weights),
            2,
            10,
            {"a": 2.5, "b": 5.5},
        )
    failed(bp.peek(f, x, background=bg, weights=[-1, 2]), "ERR_DOMAIN")


def test_t04_replayed_permutations_and_rng():
    def f(a, b):
        return a * b

    opts = dict(x=dict(a=2, b=3), reference=dict(a=0, b=0), mode="permutation")
    before = random.getstate()
    np_before = np.random.get_state()
    paths = [["a", "b"], ["b", "a"]]
    r = bp.shapley(f, design={"permutations": paths}, **opts)
    explain(r, 0, 6, {"a": 3, "b": 3}, kind="sampled")
    paths_out = r.methods["shapley"]["path_contributions"]
    assert [p["value"] for p in paths_out] == [{"a": 0, "b": 6}, {"a": 6, "b": 0}]
    generated = bp.shapley(f, seed=7, n_permutations=16, **opts)
    assert generated.status == "OK"
    close(sum(row["value"] for row in generated.attributions), 6)
    assert all(row["se"] >= 0 for row in generated.attributions)
    assert random.getstate() == before
    np.testing.assert_equal(np.random.get_state(), np_before)


def test_t05_class_indicator():
    def decide(amount, eligible):
        return "approved" if amount >= 10 and eligible else "denied"

    r = bp.peek(
        decide,
        dict(amount=10, eligible=True),
        reference=dict(amount=5, eligible=False),
        target="approved",
    )
    assert len(r.values) == 1
    explain(r, 0, 1, {"amount": 0.5, "eligible": 0.5}, next(iter(r.values)))


def test_t06_t07_hard_constraints_and_atomic_group():
    def allocation(a, b):
        assert a + b == 1
        return 2 * a + 5 * b

    opts = dict(
        x=dict(a=1, b=0),
        reference=dict(a=0, b=1),
        constraint=lambda z: z["a"] + z["b"] == 1,
    )
    for mode in ["exact", "permutation"]:
        failed(bp.shapley(allocation, mode=mode, **opts), "ERR_INVALID_COALITION")
    explain(
        bp.peek(allocation, groups={"allocation": ["a", "b"]}, **opts),
        5,
        2,
        {"allocation": -3},
    )
    failed(
        bp.peek(allocation, groups={"g": ["a", "b"], "h": ["b"]}, **opts), "ERR_DOMAIN"
    )


def test_t08_shared_calls():
    seen = []

    def f(a, b):
        seen.append((a, b))
        return {"total": a + 2 * b, "accepted": a >= 2}

    for targets in [["total"], ["total", "accepted"]]:
        seen.clear()
        r = bp.peek(f, dict(a=2, b=3), reference=dict(a=0, b=1), target=targets)
        explain(r, 2, 8, {"a": 2, "b": 4}, "total")
        if "accepted" in targets:
            explain(r, 0, 1, {"a": 1, "b": 0}, "accepted")
        assert len(seen) == r.evaluation_stats["calls"] == 5
        assert seen[:2] == [(2, 3)] * 2
        assert set(seen[2:]) == {(0, 1), (2, 1), (0, 3)}


def test_t09_null_players_and_symmetry():
    opts = dict(x=dict(a=4, b=9), reference=dict(a=1, b=2))

    def f(a, b):
        return 5 + 2 * a

    explain(bp.peek(f, **opts), 7, 13, {"a": 6, "b": 0})
    explain(bp.peek(f, fixed=["a", "b"], **opts), 13, 13, {})
    explain(bp.peek(lambda a, b: -2, **opts), -2, -2, {"a": 0, "b": 0})
    xor = bp.peek(
        lambda a, b: a != b, dict(a=True, b=True), reference=dict(a=False, b=False)
    )
    explain(xor, 0, 0, {"a": 0, "b": 0})


def test_t10_unknown_levels():
    seen = []

    def tariff(tariff):
        seen.append(tariff)
        return 5 if tariff == "basic" else 8

    r = bp.shapley(tariff, dict(tariff="basic"))
    failed(r, "ERR_NO_REFERENCE")
    assert "WARN_UNKNOWN_LEVELS" in codes(r)
    assert set(seen) <= {"basic"}


def test_t11_budget_preflight():
    seen = []

    def add(a, b, c):
        seen.append((a, b, c))
        return a + b + c

    r = bp.shapley(
        add,
        dict(a=1, b=2, c=3),
        reference=dict(a=0, b=0, c=0),
        budget=2,
        mode="exact",
        cache=False,
    )
    failed(r, "ERR_BUDGET")
    assert seen == [(1, 2, 3)] * 2 and r.evaluation_stats["calls"] == 2


def test_t12_nonrepeatable():
    counter = iter([0, 1])
    failed(bp.peek(lambda a: next(counter), dict(a=1)), "ERR_NONDETERMINISTIC")


def test_t13_output_failures():
    for f, code in [
        (lambda a: float("nan"), "ERR_NONFINITE"),
        (lambda a: 1 / 0, "ERR_EVALUATION"),
        (lambda a: {"a" if a else "b": 1}, "ERR_OUTPUT_SCHEMA"),
        (lambda a: "denied", "ERR_OUTPUT_TARGET"),
    ]:
        failed(bp.peek(f, dict(a=1), reference=dict(a=0)), code)


def test_t14_native_paths_and_binding():
    calls = []

    def loan(record):
        calls.append(record)
        assert record["flags"] == [True, False]
        assert record["loan"]["id"] == "L1"
        return record["loan"]["amount"]

    x = {"loan": {"amount": 100, "id": "L1"}, "flags": [True, False]}
    ref = {"loan": {"amount": 60, "id": "L1"}, "flags": [True, False]}
    opts = dict(call_mode="single", features={"amount": ["loan", "amount"]})
    assert bp.inspect_inputs(loan, x, **opts).status == "OK" and not calls
    explain(bp.peek(loan, x, reference=ref, **opts), 60, 100, {"amount": 40})
    assert x["loan"]["amount"] == 100 and ref["loan"]["amount"] == 60
    failed(bp.peek(loan, x), "ERR_AMBIGUOUS_CALL")

    def matrix(m):
        assert m.shape == (2, 2) and m.dtype == np.int32 and m[1, 0] == 3
        return m[0, 1]

    arr = np.array([[1, 7], [3, 4]], dtype=np.int32)
    baseline = np.array([[1, 2], [3, 4]], dtype=np.int32)
    r = bp.peek(
        matrix,
        arr,
        reference=baseline,
        call_mode="single",
        features={"m\u00b2": [0, 1]},
    )
    explain(r, 2, 7, {"m\u00b2": 5})
    assert arr[0, 1] == 7 and baseline[0, 1] == 2

    def position(a, /, b=4):
        return a + b

    r = bp.peek(position, [2], reference=[1], call_mode="positional")
    assert r.status == "OK" and r.values["value"] == 6
    assert r.attributions[0]["value"] == 1

    class Tier(Enum):
        A = 1
        B = 2

    def tier(t):
        assert isinstance(t, Tier)
        return int(t is Tier.B)

    explain(bp.peek(tier, dict(t=Tier.B), reference=dict(t=Tier.A)), 0, 1, {"t": 1})
    leap = date(2024, 2, 28)
    r = bp.peek(
        lambda d: (d - leap).days,
        dict(d=date(2024, 3, 1)),
        reference=dict(d=leap),
        domain={"d": {"units": "days", "step": 1}},
    )
    explain(r, 0, 2, {"d": 2})


def test_t15_missing_and_bool_identity():
    def read(flag, field, nan, number):
        assert field is None and np.isnan(nan) and type(number) is int
        assert type(flag) is bool
        return int(flag)

    x = dict(flag=True, field=None, nan=float("nan"), number=1)
    opts = dict(fixed=["field", "nan", "number"])
    explain(bp.peek(read, x, reference={**x, "flag": False}, **opts), 0, 1, {"flag": 1})
    invalid = bp.peek(read, x, reference={**x, "flag": 0}, **opts)
    assert invalid.status == "ERROR" and not invalid.attributions


def test_t16_batch_shape_and_rows():
    sizes = []

    def raw(a):
        raise AssertionError("Unexpected scalar retry")

    def batch(cases):
        sizes.append(len(cases))
        return [z["a"] + 1 for z in cases]

    changes = [dict(a=i) for i in [1, 2, 3]]
    opts = dict(x=dict(a=0), budget=4, cache=False)
    r = bp.what_if(raw, changes=changes[:2], batch=batch, **opts)
    assert r.status == "OK" and [row["value"] for row in r.scenarios] == [2, 3]
    assert sum(sizes) == r.evaluation_stats["calls"] == 4 and 2 in sizes
    sizes.clear()
    r = bp.what_if(raw, changes=changes, batch=batch, **opts)
    assert r.status != "OK" and "ERR_BUDGET" in codes(r)
    assert 3 not in sizes and sum(sizes) <= 4
    failed(
        bp.what_if(raw, changes=changes, batch=lambda rows: [], **opts),
        "ERR_OUTPUT_SCHEMA",
    )


def test_t17_affine_mixed_fit():
    def row(qty, tariff):
        return dict(qty=float(qty), tariff=tariff)

    design = {
        "train": [row(2, "A"), row(4, "A"), row(2, "B"), row(0, "B")],
        "holdout": [row(0, "A"), row(4, "B")],
    }
    domain = {
        "qty": dict(type="continuous", min=0, max=4, scale=2),
        "tariff": dict(type="nominal", levels=["A", "B"]),
    }
    opts = dict(x=row(2, "A"), domain=domain, width=1, ridge=0)

    def f(qty, tariff):
        return 5 + 3 * qty + 7 * (tariff == "B")

    r = bp.local_surrogate(f, design=design, **opts)
    assert r.status == "OK" and not r.attributions
    assert len(r.local_surrogate) == 3
    for term, expected in zip(r.local_surrogate, [11, 6, 7]):
        close(term["coefficient"], expected)
    close(r.methods["lime"]["rmse"]["value"], 0)
    close(r.methods["lime"]["r2"]["value"], 1)
    constant = bp.local_surrogate(lambda qty, tariff: 2, design=design, **opts)
    assert constant.methods["lime"]["r2"]["value"] is None
    close(constant.methods["lime"]["rmse"]["value"], 0)
    overlap = {**design, "holdout": design["train"][:2]}
    leaked = bp.local_surrogate(f, design=overlap, **opts)
    assert leaked.status != "OK" and leaked.diagnostics


def test_t18_bad_fidelity():
    design = {
        "train": [dict(a=a) for a in [-1.0, 0.0, 1.0]],
        "holdout": [dict(a=a) for a in [-3.0, -2.0, 2.0, 3.0]],
    }
    r = bp.local_surrogate(
        lambda a: a * a,
        dict(a=0.0),
        design=design,
        domain={"a": dict(min=-3, max=3, scale=1)},
        width=3,
        ridge=0,
    )
    w = exp(-1 / 9)
    close(r.local_surrogate[0]["coefficient"], 2 * w / (1 + 2 * w))
    close(r.local_surrogate[1]["coefficient"], 0)
    assert r.methods["lime"]["r2"]["value"] < 0
    assert "WARN_LOW_FIDELITY" in codes(r) and not r.attributions


def test_t19_grid_jump():
    def step(x):
        return 20 if x < 60 else 50

    r = bp.profile(
        step,
        dict(x=59.0),
        feature="x",
        grid=[58.0, 59.0, 60.0, 61.0],
        threshold_delta=20,
    )
    assert [row["value"] for row in r.profiles] == [20, 20, 50, 50]
    bad = bp.profile(
        step, dict(x=59.0), feature="x", grid=[57.0, 60.0], domain={"x": {"min": 58}}
    )
    assert bad.status == "PARTIAL" and "ERR_DOMAIN" in codes(bad)
    assert bad.profiles[0]["value"] is None and bad.profiles[0]["status"] != "OK"
    assert len(r.jumps) == 1
    assert [r.jumps[0][key] for key in ["lower", "upper", "delta"]] == [59, 60, 30]


@pytest.mark.parametrize("x,derivative,elasticity", [(2.0, 4, 2), (0.0, 0.5, None)])
def test_t20_boundary(x, derivative, elasticity):
    r = bp.sensitivity(
        lambda x: x * x,
        dict(x=x),
        feature="x",
        h=0.5,
        domain={"x": {"min": 0, "max": 3}},
    )
    row = r.sensitivity[0]
    assert row["side"] == ("central" if x else "forward")
    assert row["elasticity_status"] == ("OK" if x else "NOT_APPLICABLE")
    assert row["derivative"] == derivative and row["elasticity"] == elasticity


def test_t21_candidate_filter():
    changes = [
        BASE,
        dict(qty=15, delivery="express"),
        dict(qty=30, delivery="standard"),
    ]
    r = bp.what_if(cost, ORDER, changes=changes, goal=lambda value: value <= 135)
    assert [row["value"] for row in r.scenarios] == [120, 140, 160]
    assert [row["index"] for row in r.scenarios if row["match"]] == [0]
    c = bp.sensitivity(
        cost,
        ORDER,
        "delivery",
        domain={"delivery": {"levels": ["express", "standard"]}},
    )
    assert c.status == "OK" and all(row["derivative"] is None for row in c.sensitivity)
    assert [
        row["delta"] for row in c.sensitivity if row["candidate"] == "standard"
    ] == [-10]


def test_t22_weighted_importance():
    def score(a, b):
        return a - 2 * b

    opts = dict(
        cases=[dict(a=2, b=1), dict(a=4, b=3)],
        target_weights=[1, 3],
        reference=dict(a=0, b=0),
    )
    r = bp.importance(score, **opts)
    assert r.status == "OK"
    assert {row["feature_id"]: row["value"] for row in r.importance} == {
        "a": 3.5,
        "b": 5,
    }
    missing = bp.importance(score, constraint=lambda z: z["a"] <= 2, **opts)
    assert missing.status == "PARTIAL" and not missing.importance
    assert r.methods["importance"]["coverage"] == 2
    assert missing.methods["importance"]["coverage"] == 1

"""Run after installing blackboxpeeker with the plot and tables extras."""

from collections import namedtuple
from dataclasses import dataclass
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from blackboxpeeker import (
    as_table,
    importance,
    inspect_inputs,
    interactions,
    local_surrogate,
    peek,
    profile,
    sensitivity,
    shapley,
    what_if,
)


def cost(qty, delivery):
    return 100 + 2 * qty + (10 if delivery == "express" else 0)


x = {"qty": 20, "delivery": "express"}
ref = {"qty": 10, "delivery": "standard"}
space = {
    "qty": {"type": "integer", "min": 1, "max": 50},
    "delivery": {"levels": ["standard", "express"]},
}


# E05. A whole portfolio is one argument. Only the selected cells move.
def portfolio(amount, rate, fee):
    return {
        "loan": {"amount": amount, "id": "L1"},
        "rates": np.array([[1.0, rate]]),
        "fees": pd.DataFrame({"charge": [fee, 4.0]}),
    }


def invoice(record):
    assert record["loan"]["id"] == "L1"
    return (
        record["loan"]["amount"] * record["rates"][0, 1]
        + record["fees"]["charge"].iloc[0]
    )


features = {
    "principal": ["loan", "amount"],
    "rate": ["rates", 0, 1],
    "fee": ["fees", "charge", 0],
}
bill = peek(
    invoice,
    portfolio(100.0, 2.0, 3.0),
    portfolio(60.0, 1.0, 1.0),
    call_mode="single",
    features=features,
)
assert bill.status == "OK" and bill.values["value"] == 203
assert sum(row["value"] for row in as_table(bill)) == 142

pos = peek(lambda a, b, /: a - b, [5, 2], [1, 1], call_mode="positional")
assert pos.values["value"] == 3

# Replace one field without changing the caller's object.
Box = namedtuple("Box", ["size"])
adapter = {
    "get": lambda obj, path: getattr(obj, path[0]),
    "set": lambda obj, path, value: obj._replace(**{path[0]: value}),
}
box = peek(
    lambda b: b.size,
    Box(3),
    Box(1),
    call_mode="single",
    features={"size": ["size"]},
    adapter=adapter,
)
assert box.attributions[0]["value"] == 2


# E06. A single evaluation supplies several targets.
def order(qty, delivery):
    return {"total": cost(qty, delivery), "accepted": qty <= 15}


both = peek(order, x, ref, target=["total", "accepted"])
assert both.values == {"total": 150, "accepted": 0}
assert both.evaluation_stats["calls"] == 5

decision = peek(
    lambda qty: "yes" if qty <= 15 else "no", {"qty": 20}, {"qty": 10}, target="yes"
)
assert decision.attributions[0]["value"] == -1  # change in class indicator


@dataclass
class CalcResult:
    curve: list


curve = peek(
    lambda a: CalcResult([a, a * a]),
    {"a": 3},
    {"a": 2},
    target=lambda out: out.curve[1],
)
assert curve.values["value"] == 9


# E07. Compare actual scenarios and local rates of change.
options = [{"delivery": "standard"}, {"qty": 10}, {"qty": 30}]
w = what_if(cost, x, options, domain=space, goal=lambda y: y <= 135)
assert w.scenarios[0]["delta"] == -10
assert [row["index"] for row in w.scenarios if row["match"]] == [1]
numeric = profile(cost, x, "qty", [10, 15, 20], domain=space)
categories = profile(cost, x, "delivery", ["standard", "express"], domain=space)
assert len(numeric.profiles) == 3 and len(categories.profiles) == 2
step = profile(
    lambda a: 20 if a < 60 else 50,
    {"a": 59.0},
    "a",
    [58.0, 59.0, 60.0, 61.0],
    threshold_delta=20,
)
assert step.jumps[0]["delta"] == 30
s = sensitivity(lambda a: a * a, {"a": 2.0}, "a", h=0.5)
assert s.sensitivity[0]["derivative"] == 4 and s.sensitivity[0]["elasticity"] == 2


def product(a, b):
    return a * b


zero = {"a": 0, "b": 0}
point = {"a": 2, "b": 3}
joint = interactions(product, zero, point)
assert joint.interactions[0]["value"] == 6
imp = importance(
    cost, [x, {"qty": 15, "delivery": "standard"}], ref, target_weights=[1, 3]
)
assert sum(row["value"] for row in imp.importance) == 15
result = peek(cost, x, ref)
print(result.summary())
print(as_table(result))
json.dumps(result.to_dict(), allow_nan=False)
for run, table in [
    (result, "attributions"),
    (numeric, "profiles"),
    (categories, "profiles"),
]:
    ax = run.plot(table)
    plt.close(ax.figure)


# E08. Diagnose a failed analysis before using its numbers.
def has_code(run, code):
    return any(item["code"] == code for item in run.diagnostics)


unstable = iter([1, 2])
assert has_code(peek(lambda a: next(unstable), {"a": 1}), "ERR_NONDETERMINISTIC")
# Use a repeatable function instead. Declare the legal levels for local sampling.
assert has_code(inspect_inputs(cost, x), "WARN_UNKNOWN_LEVELS")
assert not has_code(inspect_inputs(cost, x, domain=space), "WARN_UNKNOWN_LEVELS")
assert has_code(shapley(cost, x, ref, budget=2, mode="exact"), "ERR_BUDGET")
assert shapley(cost, x, ref, budget=5, mode="exact").status == "OK"


def mixed(a):
    return {"amount": a, "label": "regular"}


assert has_code(peek(mixed, {"a": 2}, {"a": 1}), "ERR_OUTPUT_TARGET")
assert peek(mixed, {"a": 2}, {"a": 1}, target="amount").status == "OK"

# The same complete orders and separate validation cases appear in the R guide.
paths = {"permutations": [["a", "b"], ["b", "a"]]}
p = shapley(product, point, zero, mode="permutation", design=paths)
assert [row["value"] for row in p.attributions] == [3, 3]
split = {
    "train": [{"a": v} for v in (0.0, 1.0, 2.0)],
    "holdout": [{"a": v} for v in (0.5, 1.5)],
}
fit = local_surrogate(
    lambda a: 2 * a + 1,
    {"a": 1.0},
    ridge=0,
    design=split,
    domain={"a": {"scale": 1.0, "min": 0.0, "max": 2.0}},
)
assert abs(fit.methods["lime"]["r2"]["value"] - 1) < 1e-10

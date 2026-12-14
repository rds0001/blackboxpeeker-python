"""Finite response comparisons and per-case attribution aggregation."""

from collections.abc import Mapping
from math import isfinite
from time import monotonic
import numpy as np
from ._domain import normalize
from ._result import check, Issue, PeekResult
from ._surrogate import choices


def expand(d, record):
    check(isinstance(record, Mapping), "Supply a mapping of changes.")
    changes = {}
    for name, value in record.items():
        if name in d.players and name not in d.fields:
            check(
                isinstance(value, Mapping) and value.keys() == set(d.players[name]),
                f"Specify all members of {name}.",
            )
            values = value
        else:
            values = {name: value}
        check(not changes.keys() & values.keys(), "Specify each feature only once.")
        changes.update(values)
    return changes


def compare(ev, records, table, feature=None, goal=None):
    r, d = ev.r, ev.d
    cases = []
    rows = []
    for i, record in enumerate(records):
        row = dict(
            index=i, feature_id=feature, candidate=record if feature is None else record[feature]
        )
        try:
            values = expand(d, record)
            cases.append(d.change(values))
            changed = [k for k, v in values.items() if d.fields[k].x != v]
            row.update(
                status="OK",
                changed=changed,
                feature_id=feature if feature is not None else ", ".join(changed),
            )
        except Issue as e:
            if e.code != "ERR_DOMAIN":
                raise
            row.update(status=e.code, code=e.code, changed=[])
            r._note(e.code, f"Candidate {i}: {e}")
        rows.append(row)
    outputs = iter(ev.evaluate(cases))
    for row in rows:
        valid = row["status"] == "OK"
        values = next(outputs) if valid else [None] * len(r.targets)
        for t, y in zip(r.targets, values):
            match = None
            if valid and goal is not None:
                match = goal(float(y))
                check(isinstance(match, (bool, np.bool_)), "Return Boolean from goal.")
                match = bool(match)
            table.append(
                dict(
                    **row,
                    target_id=t,
                    value=float(y) if valid else None,
                    delta=float(y) - r.values[t] if valid else None,
                    match=match,
                )
            )
    if not cases:
        return "ERROR"
    if len(cases) < len(records):
        return "PARTIAL"
    return "OK"


def scenarios(ev, changes, goal=None):
    if isinstance(changes, Mapping):
        changes = [changes]
    changes = list(changes)
    check(
        changes and (goal is None or callable(goal)),
        "Supply changes and optionally a goal predicate.",
    )
    status = compare(ev, changes, ev.r.scenarios, goal=goal)
    ev.r.methods["what_if"] = dict(
        status=status,
        coverage=sum(row["status"] == "OK" for row in ev.r.scenarios) / len(ev.r.scenarios),
    )


def grid_for(d, name):
    check(name in d.players, "Choose an active feature or group.")
    if name not in d.fields:
        return choices(d, name)
    f = d.fields[name]
    if f.levels is not None:
        return list(f.levels)
    if f.schema["provenance"]["scale"] == "heuristic":
        d.r._note("WARN_HEURISTIC_DOMAIN", f"Supply bounds or scale for {name}.")
    if f.step:
        return [
            f.move(round(j) * f.step)
            for j in np.linspace(np.ceil(f.left / f.step), np.floor(f.right / f.step), 5)
        ]
    return [f.move(t) for t in np.linspace(f.left, f.right, 5)]


def profile(ev, feature=None, grid=None, threshold_delta=None):
    d, r = ev.d, ev.r
    check(
        threshold_delta is None or threshold_delta > 0 and isfinite(threshold_delta),
        "Use a positive threshold_delta.",
    )
    if feature is None:
        feature = next(iter(d.players), None)
    check(feature in d.players, "Choose an active feature or group.")
    states = grid_for(d, feature) if grid is None else list(grid)
    is_group = feature not in d.fields
    x = {k: d.fields[k].x for k in d.players[feature]} if is_group else d.fields[feature].x
    unique = []
    for value in [*states, x]:
        if not any(
            value == other
            and isinstance(value, (bool, np.bool_)) == isinstance(other, (bool, np.bool_))
            for other in unique
        ):
            unique.append(value)
    states = unique
    quantitative = not is_group and d.fields[feature].quant
    check(quantitative or threshold_delta is None, "Use a numeric grid for threshold_delta.")
    if quantitative:
        try:
            states.sort()
        except TypeError:
            pass
    status = compare(ev, [{feature: v} for v in states], r.profiles, feature)
    if len(states) < 2:
        status = "NOT_APPLICABLE"
        r._note("ERR_INSUFFICIENT_DESIGN", "Only x available. Supply a grid.")
    if threshold_delta is not None and quantitative:
        for t in r.targets:
            rows = [row for row in r.profiles if row["target_id"] == t]
            for a, b in zip(rows, rows[1:]):
                if a["status"] == b["status"] == "OK":
                    delta = b["value"] - a["value"]
                    if abs(delta) >= threshold_delta:
                        lo, hi = a["candidate"], b["candidate"]
                        r.jumps.append(
                            dict(
                                target_id=t,
                                feature_id=feature,
                                lower=lo,
                                upper=hi,
                                delta=delta,
                                width=hi - lo,
                            )
                        )
    r.limits.append(
        "Only adjacent grid changes are observed. Threshold locations between them remain unknown."
    )
    r.methods["profile"] = dict(
        status=status,
        quantitative=quantitative,
        coverage=sum(row["status"] == "OK" for row in r.profiles) / len(r.profiles),
    )


def sensitivity(ev, feature, h=None):
    d, r = ev.d, ev.r
    check(feature in d.players, "Choose an active feature or group.")
    field = d.fields.get(feature)
    if field is None or field.type != "continuous":
        check(h is None, "Use a profile grid for discrete alternatives.")
        profile(ev, feature)
        r.sensitivity = [
            dict(
                **row,
                side="contrast",
                derivative=None,
                elasticity=None,
                elasticity_status="NOT_APPLICABLE",
            )
            for row in r.profiles
        ]
        r.methods["sensitivity"] = r.methods["profile"].copy()
        return
    check(h is not None and h > 0 and isfinite(h), "Specify a positive finite h.")
    check(
        field.move(h) > field.x and field.move(-h) < field.x, "Increase h to a representable step."
    )
    cases = []
    sides = []
    for sign in (-1, 1):
        try:
            v = field.move(sign * h)
            check(v != field.x, "Increase h to a representable step.")
            cases.append(d.change({feature: v}))
            sides.append(sign)
        except Issue as e:
            if e.code != "ERR_DOMAIN":
                raise
    check(cases, "No legal step. Change h or check bounds.")
    sides = dict(zip(sides, ev.evaluate(cases)))
    derivative = (sides.get(1, ev.original) - sides.get(-1, ev.original)) / (h * len(sides))
    side = "central" if len(sides) == 2 else "forward" if 1 in sides else "backward"
    if len(sides) == 2:
        left, right = ev.original - sides[-1], sides[1] - ev.original
        if np.any(np.abs(left - right) > np.maximum(np.abs(left), np.abs(right))):
            r._note("WARN_UNSTABLE", "One-sided changes disagree. Inspect a finer profile.")
    for t, dy in zip(r.targets, derivative):
        elastic = float(dy * field.x / r.values[t]) if r.values[t] and field.x else None
        r.sensitivity.append(
            dict(
                target_id=t,
                feature_id=feature,
                h=h,
                side=side,
                derivative=float(dy),
                elasticity=elastic,
                elasticity_status="OK" if elastic is not None else "NOT_APPLICABLE",
            )
        )
    r.limits.append(
        "Finite differences depend on h. Verify smoothness and meaningful elasticity units."
    )
    r.methods["sensitivity"] = dict(status="OK")


def interactions(ev, alternatives):
    d, r = ev.d, ev.r
    check(
        len(alternatives) == 2 and set(alternatives) <= d.players.keys(),
        "Supply alternatives for two active players.",
    )
    a, b = alternatives
    records = [{a: alternatives[a]}, {b: alternatives[b]}, alternatives]
    u, v, w = ev.evaluate([d.change(expand(d, row)) for row in records])
    for t, delta in zip(r.targets, w - u - v + ev.original):
        r.interactions.append(
            dict(target_id=t, first=a, second=b, alternatives=alternatives, value=float(delta))
        )
    r.design["alternatives"] = alternatives
    r.methods["interactions"] = dict(status="OK")


def aggregate(f, cases, reference, target_weights, options):
    from ._api import shapley, _fail

    r = PeekResult()
    start = monotonic()
    try:
        cases = list(cases)
        weights = normalize(target_weights, len(cases))
        budget = options.pop("budget", 1024)
        limit = options.pop("time_limit", None)
        r.evaluation_stats.update(calls=0, cache_hits=0, budget=budget, log=[])
        sums = {}
        coverage = 0
        parts = []
        partial = False
        r.design.update(cases=cases, target_weights=weights, designs=[])
        for i, (z, w) in enumerate(zip(cases, weights)):
            remaining = budget - r.evaluation_stats["calls"]
            time_left = limit - (monotonic() - start) if limit is not None else None
            if remaining <= 0 or time_left is not None and time_left <= 0:
                r._note("ERR_BUDGET", "Increase the total budget or time limit.")
                break
            result = shapley(f, z, reference, budget=remaining, time_limit=time_left, **options)
            r.design["designs"].append(result.design)
            r.diagnostics.extend(result.diagnostics)
            for k in ("calls", "cache_hits"):
                r.evaluation_stats[k] += result.evaluation_stats.get(k, 0)
            r.evaluation_stats["log"].extend(result.evaluation_stats.get("log", []))
            parts.append(
                dict(
                    index=i,
                    status=result.status,
                    attributions=result.attributions,
                    values=result.values,
                    baseline=result.reference["baseline"],
                )
            )
            if result.status == "PARTIAL":
                partial = True
            if result.status == "ERROR":
                continue
            keys = {(a["target_id"], a["feature_id"]): a["value"] for a in result.attributions}
            if coverage == 0:
                r.targets, r.input_schema, r.output_schema = (
                    result.targets,
                    result.input_schema,
                    result.output_schema,
                )
                r.reference = result.reference.copy()
                r.assumptions = result.assumptions
                sums = dict.fromkeys(keys, 0.0)
            elif result.reference["baseline"] != r.reference["baseline"]:
                r.reference["baseline"] = {}
            check(
                sums.keys() == keys.keys() and r.output_schema == result.output_schema,
                "Use a common output schema and players across all cases.",
                "ERR_OUTPUT_SCHEMA",
            )
            for key, v in keys.items():
                sums[key] += w * abs(v)
            coverage += 1
        if coverage == len(cases):
            if partial:
                r.status = "PARTIAL"
            r.importance = [dict(feature_id=k, target_id=t, value=v) for (t, k), v in sums.items()]
        else:
            r._note(
                "WARN_PARTIAL_COVERAGE",
                "Resolve failed cases before computing aggregate importance.",
            )
            r.status = "PARTIAL" if coverage else "ERROR"
        r.methods["importance"] = dict(
            status=r.status, coverage=coverage, cases=parts, total=len(cases)
        )
    except Exception as e:
        _fail(r, "importance", e)
    return r

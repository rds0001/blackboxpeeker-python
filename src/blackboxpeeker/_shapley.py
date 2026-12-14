"""Hybrid games on atomic features and disjoint groups."""

from math import comb
import numpy as np
from ._result import check, Issue


def explain(ev, mode="auto", n_permutations=32):
    d, r = ev.d, ev.r
    ids = list(d.players)
    n, m = len(ids), len(d.base)
    check(m, "Supply reference or background for Shapley values.", "ERR_NO_REFERENCE")
    check(mode in ("auto", "exact", "permutation"), "Choose auto, exact or permutation.")
    check(type(n_permutations) is int and n_permutations > 0, "Use a positive n_permutations.")
    replay = ev.design.get("permutations")
    if replay is not None:
        check(mode != "exact", "Remove permutations for exact Shapley.")
        mode = "permutation"
    costs = {}

    def game(subset):
        k = frozenset(subset)
        if k not in costs:
            try:
                hybrids = [d.hybrid(b, k) for b in d.base]
            except Issue as e:
                if e.code != "ERR_DOMAIN":
                    raise
                raise Issue(
                    "ERR_INVALID_COALITION",
                    f"Illegal hybrid for {sorted(k)}. Group dependent inputs or revise the reference.",
                ) from e
            costs[k] = np.asarray(d.weights) @ ev.evaluate(hybrids)
        return costs[k]

    full = frozenset(ids)
    costs[full] = ev.original
    enough = not n or (n <= ev.remaining.bit_length() and ((1 << n) - 1) * m <= ev.remaining)
    exact = not n or mode == "exact" or (mode == "auto" and n <= 8 and enough)
    phi = np.zeros((n, len(r.targets)))
    se = None
    info = dict(status="OK", estimate_kind="exact" if exact else "sampled")
    r.assumptions.append("Hybrid inputs can break dependencies across players.")
    if exact:
        check(
            enough, "Increase budget for exact enumeration or use permutation mode.", "ERR_BUDGET"
        )
        # Increasing bit masks give a stable evaluation order across languages.
        coalitions = [
            frozenset(name for i, name in enumerate(ids) if mask & (1 << i))
            for mask in range(1 << n)
        ]
        scores = [game(subset) for subset in coalitions]
        for mask, subset in enumerate(coalitions):
            for j, name in enumerate(ids):
                if name not in subset:
                    phi[j] += (scores[mask | (1 << j)] - scores[mask]) / (
                        n * comb(n - 1, len(subset))
                    )
    else:
        count = n_permutations if replay is None else len(replay)
        check(count >= 2, "Request at least two complete permutations.", "ERR_INSUFFICIENT_DESIGN")
        if replay is not None:
            check(
                all(
                    isinstance(order, (list, tuple)) and len(order) == n and set(order) == full
                    for order in replay
                ),
                "Each permutation must contain every player once.",
                "ERR_INSUFFICIENT_DESIGN",
            )
        check(
            n * m <= ev.remaining, "Increase budget for at least two complete paths.", "ERR_BUDGET"
        )
        paths = []
        orders = r.design["permutations"] = []
        for i in range(count):
            order = [ids[j] for j in ev.rng.permutation(n)] if replay is None else list(replay[i])
            sets = [frozenset(order[:j]) for j in range(n + 1)]
            required = m * sum(k not in costs for k in sets)
            if ev.remaining < required:
                break
            steps = np.empty_like(phi)
            previous = game(())
            for name, k in zip(order, sets[1:]):
                current = game(k)
                steps[ids.index(name)] = current - previous
                previous = current
            orders.append(order)
            paths.append(steps)
        k = len(paths)
        check(k >= 2, "Increase budget for at least two complete permutations.", "ERR_BUDGET")
        if k < count:
            r._note("WARN_PARTIAL_COVERAGE", f"Used {k} of {count} paths. Increase budget.")
            info["status"] = "PARTIAL"
        phi = np.mean(paths, axis=0)
        if replay is None:
            variance = np.var(paths, axis=0, ddof=1)
            info["variance"] = {
                t: dict(zip(ids, variance[:, j].tolist())) for j, t in enumerate(r.targets)
            }
            se = np.sqrt(variance / k)
        else:
            info["se_reason"] = "Supplied permutations may be dependent."
        info.update(
            n_permutations=k,
            path_contributions=[
                {t: dict(zip(ids, p[:, j].tolist())) for j, t in enumerate(r.targets)}
                for p in paths
            ],
        )

    baseline = game(())
    residual = ev.original - baseline - phi.sum(axis=0)
    check(
        np.all(np.isfinite(phi)) and np.all(np.isfinite(residual)),
        "Rescale extreme outputs.",
        "ERR_NONFINITE",
    )
    if not np.allclose(ev.original, baseline + phi.sum(axis=0), rtol=1e-8, atol=1e-9):
        r._note(
            "WARN_UNSTABLE", "Large additivity residual. Check output scale and reproducibility."
        )
    r.reference["baseline"] = dict(zip(r.targets, baseline.tolist()))
    info["residual"] = dict(zip(r.targets, residual.tolist()))
    r.methods["shapley"] = info
    for j, t in enumerate(r.targets):
        for i, feature in enumerate(ids):
            r.attributions.append(
                dict(
                    target_id=t,
                    feature_id=feature,
                    value=float(phi[i, j]),
                    baseline=float(baseline[j]),
                    estimate_kind=info["estimate_kind"],
                    se=None if se is None else float(se[i, j]),
                )
            )

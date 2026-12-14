"""LIME-style mixed design with honest held-out scoring."""

from math import ceil, floor, isfinite, prod
import numpy as np
from ._result import check, Issue

INSUFFICIENT = "ERR_INSUFFICIENT_DESIGN"


def choices(d, player):
    """Finite neighborhood, or None for a continuous coordinate."""
    members = d.players[player]
    if player not in d.fields:
        states = []
        for z in [d.x, *d.base]:
            state = {k: d.get(z, d.paths[k]) for k in members}
            if state not in states:
                states.append(state)
        return states
    f = d.fields[player]
    if f.levels is not None:
        return f.levels
    if not f.scale or f.left == f.right:
        return [f.x]
    if f.step:
        start, stop = ceil(f.left / f.step), floor(f.right / f.step)
        if stop - start <= 512:
            return [f.move(j * f.step) for j in range(start, stop + 1)]
    return None


def local_fields(d):
    active = {}
    for player in d.players:
        states = choices(d, player)
        if states is not None and len(states) < 2:
            d.r._note(
                "WARN_PARTIAL_COVERAGE",
                f"{player} held fixed. Supply scale, alternatives or group records.",
            )
            continue
        if player in d.fields and d.fields[player].schema["provenance"]["scale"] == "heuristic":
            d.r._note(
                "WARN_HEURISTIC_DOMAIN",
                f"Exploring {player} around x using scale {d.fields[player].scale}. Supply a domain.",
            )
        active[player] = states
    return active


def sample(ev, active, n_train, n_holdout, info):
    d = ev.d
    replay = "train" in ev.design or "holdout" in ev.design
    info.update(attempts=0, rejected=0, duplicates=0)

    def code(z):
        return tuple(d.values(z).values())

    if replay:
        check(
            "train" in ev.design and "holdout" in ev.design,
            "Provide both train and holdout calls.",
            INSUFFICIENT,
        )
        train, test = ([d.project(z) for z in ev.design[k]] for k in ("train", "holdout"))
        sets = [set(map(code, rows)) for rows in (train, test)]
        check(
            len(sets[0]) == len(train) and len(sets[1]) == len(test),
            "Remove duplicate calls from each design split.",
            INSUFFICIENT,
        )
        check(not sets[0] & sets[1], "Training and holdout cases overlap.", INSUFFICIENT)
        for z in train + test:
            vals = d.values(z)
            for name, members in d.players.items():
                if name not in active:
                    check(
                        all(vals[k] == d.fields[k].x for k in members),
                        f"Provide scale or states for {name}.",
                    )
                elif name not in d.fields:
                    check(
                        {k: vals[k] for k in members} in active[name],
                        f"Use explicit group states for {name}.",
                    )
        info.update(attempts=len(train) + len(test), acceptance=1.0)
        return train, test
    requested = n_train + n_holdout
    size = min(requested, ev.remaining)
    seen = {code(d.x)}
    rows = [d.x]
    upper = prod(len(states) if states is not None else size + 1 for states in active.values())
    for _ in range(min(20 * size, 20000)):
        if len(rows) >= min(size, upper):
            break
        changes = {}
        for name, states in active.items():
            if states is not None:
                v = states[ev.rng.integers(len(states))]
            else:
                f = d.fields[name]
                step = f.step
                delta = (
                    ev.rng.integers(ceil(f.left / step), floor(f.right / step) + 1) * step
                    if step
                    else ev.rng.uniform(f.left, f.right)
                )
                v = f.move(delta)
            changes.update({name: v} if name in d.fields else v)
        info["attempts"] += 1
        try:
            z = d.change(changes)
        except Issue as e:
            if e.code != "ERR_DOMAIN":
                raise
            info["rejected"] += 1
            continue
        if code(z) in seen:
            info["duplicates"] += 1
            continue
        seen.add(code(z))
        rows.append(z)
    d.r.evaluation_stats["rejected"] += info["rejected"]
    info["acceptance"] = 1 - info["rejected"] / max(info["attempts"], 1)
    if info["rejected"]:
        d.r.assumptions.append("The sampled neighborhood is restricted to feasible cases.")
    if size < requested and upper > size:
        info["status"] = "PARTIAL"
        d.r._note("WARN_PARTIAL_COVERAGE", "Budget reduced the local sample. Increase budget.")
    terms = 1 + sum(
        len(s) - 1 if s is not None and (k not in d.fields or not d.fields[k].quant) else 1
        for k, s in active.items()
    )
    cut = min(n_train, max(terms, round(len(rows) * n_train / requested)))
    return rows[:cut], rows[cut:]


def encode(d, active, rows, width):
    cases = [d.values(z) for z in rows]
    terms = [
        dict(feature_id=None, term="(Intercept)", encoding="intercept", reference=None, scale=1)
    ]
    columns = [np.ones(len(rows))]
    distances = []
    for name, states in active.items():
        members = d.players[name]
        deltas = []
        for k in members:
            f = d.fields[k]
            deltas.append(
                np.array(
                    [
                        f.diff(row[k]) / f.scale if f.quant and f.scale else float(row[k] != f.x)
                        for row in cases
                    ]
                )
            )
        distances.append(np.max(np.abs(deltas), axis=0))
        if name in d.fields and d.fields[name].quant:
            terms.append(
                dict(feature_id=name, term=name, encoding="scaled", reference=f.x, scale=f.scale)
            )
            columns.append(deltas[0])
        else:
            group = name not in d.fields
            ref = states[0] if group else f.x
            values = [{k: row[k] for k in members} if group else row[name] for row in cases]
            for state in states:
                if state != ref:
                    terms.append(
                        dict(
                            feature_id=name,
                            term=f"{name}={state}",
                            encoding="contrast",
                            reference=ref,
                            level=state,
                            scale=1,
                        )
                    )
                    columns.append(np.array([float(v == state) for v in values]))
    weights = np.exp(-np.mean(np.square(np.asarray(distances) / width), axis=0))
    return np.column_stack(columns), terms, weights


def fit(ev, active, ridge, width, n_train, n_holdout):
    r, d = ev.r, ev.d
    info = dict(width=width, ridge=ridge, status="OK", coverage=list(active))
    r.methods["lime"] = info
    train, test = sample(ev, active, n_train, n_holdout, info)
    n = len(train)
    info.update(n_train=n, n_holdout=len(test))
    check(n >= 2, "Supply more distinct feasible training calls or increase budget.", INSUFFICIENT)
    X, terms, w = encode(d, active, train + test, width)
    k = X.shape[1]
    check(w[:n].sum() > 0, "Increase width for nonzero weights.", INSUFFICIENT)
    weights = w[:n] / w[:n].sum()
    A = X[:n] * np.sqrt(weights[:, None])
    rank = int(np.linalg.matrix_rank(A))
    condition = float(np.linalg.cond(A))
    constant = [term["term"] for j, term in enumerate(terms) if j and np.ptp(X[:n, j]) == 0]
    info.update(
        rank=rank,
        columns=k,
        n_eff=float(1 / (weights @ weights)),
        unidentified=constant,
        condition=condition if isfinite(condition) else None,
    )
    if constant or rank < k or condition > 1e8:
        r._note(
            "WARN_UNSTABLE",
            f"Rank {rank}/{k}. Check variation, coverage and scales. Constant terms {constant}.",
        )
    check(
        n >= k and not constant and (rank == k or ridge > 0),
        "Supply a larger or more varied design.",
        INSUFFICIENT,
    )
    if rank < k:
        info["status"] = "PARTIAL"
    y = ev.evaluate(train + test)
    B = y[:n] * np.sqrt(weights[:, None])
    if ridge:
        A = np.vstack([A, np.sqrt(ridge) * np.eye(k)[1:]])
        B = np.vstack([B, np.zeros((k - 1, len(r.targets)))])
    beta = np.linalg.lstsq(A, B, rcond=None)[0]
    check(np.all(np.isfinite(beta)), "Rescale inputs and outputs.", "ERR_NONFINITE")
    info.update(
        holdout_status="ok",
        r2={},
        rmse={},
        r2_reason={},
        at_x=dict(zip(r.targets, beta[0].tolist())),
        observed=r.values,
    )
    if len(test) < 2 or np.count_nonzero(w[n:]) < 2:
        info.update(holdout_status="insufficient_holdout", status="PARTIAL")
        r._note(
            "WARN_PARTIAL_COVERAGE",
            "insufficient_holdout. Supply at least two distinct held-out cases.",
        )
    for j, t in enumerate(r.targets):
        rmse = r2 = None
        if info["holdout_status"] == "ok":
            obs = y[n:, j]
            pred = X[n:] @ beta[:, j]
            wt = w[n:] / w[n:].sum()
            rmse = float(np.sqrt(wt @ ((obs - pred) ** 2)))
            variance = wt @ ((obs - wt @ obs) ** 2)
            if np.ptp(obs) == 0 or variance == 0:
                info["r2_reason"][t] = "constant_holdout"
            else:
                r2 = float(1 - rmse**2 / variance)
                if r2 < 0.8:
                    r._note(
                        "WARN_LOW_FIDELITY",
                        f"Low holdout R² for {t}. Check residuals or narrow the domain.",
                    )
        info["r2"][t] = r2
        info["rmse"][t] = rmse
    table = [
        dict(**term, target_id=t, coefficient=float(beta[i, j]), fidelity=info["r2"][t])
        for j, t in enumerate(r.targets)
        for i, term in enumerate(terms)
    ]
    return table, info, dict(train=train, holdout=test)


def surrogate(ev, ridge=1e-8, width=1, n_train=64, n_holdout=16, repeats=1):
    r = ev.r
    check(
        ridge >= 0 and width > 0 and isfinite(ridge) and isfinite(width),
        "Use finite ridge >= 0 and width > 0.",
    )
    check(
        all(type(n) is int and n > 0 for n in (n_train, n_holdout, repeats)),
        "Choose positive design sizes.",
    )
    check(repeats == 1 or "train" not in ev.design, "Use one fit per replayed design.")
    r.assumptions.append(
        "Local regression coefficients depend on scale and neighborhood. Indicator predictions can fall outside [0,1]."
    )
    active = local_fields(ev.d)
    check(active, "No local variation. Supply scale, levels or group states.", INSUFFICIENT)
    results = [fit(ev, active, ridge, width, n_train, n_holdout) for _ in range(repeats)]
    table, info, design = results[0]
    if repeats > 1:
        estimates = np.array([[row["coefficient"] for row in tbl] for tbl, _, _ in results])
        for row, sd in zip(table, np.std(estimates, axis=0, ddof=1)):
            row["sd"] = float(sd)
        info["ranks"] = [part["rank"] for _, part, _ in results]
        info["repeat_designs"] = [sample for _, _, sample in results[1:]]
        if any(part["status"] == "PARTIAL" for _, part, _ in results):
            info["status"] = "PARTIAL"
    r.design.update(design)
    r.local_surrogate = table
    r.methods["lime"] = info

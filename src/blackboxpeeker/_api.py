"""Native entry points. All analyses use the same domain and evaluator."""

from ._domain import Domain
from ._evaluator import Evaluator
from ._result import PeekResult, Issue, check
from ._shapley import explain
from ._surrogate import surrogate
from . import _response


def _fail(r, method, e):
    code = e.code if isinstance(e, Issue) else "ERR_DOMAIN"
    r._note(code, str(e))
    r.methods.setdefault(str(method), {}).update(status="ERROR", code=code)
    r.status = (
        "PARTIAL" if any(v["status"] in ("OK", "PARTIAL") for v in r.methods.values()) else "ERROR"
    )


def _run(
    f,
    x,
    reference=None,
    *,
    background=None,
    weights=None,
    domain=None,
    fixed=None,
    groups=None,
    constraint=None,
    features=None,
    adapter=None,
    call_mode="auto",
    target=None,
    budget=1024,
    seed=0,
    repeat_check=True,
    tolerance=0,
    cache=True,
    batch=None,
    time_limit=None,
    design=None,
    method="auto",
    **options,
):
    r = PeekResult()
    try:
        d = Domain(
            r,
            f,
            x,
            reference,
            background,
            weights,
            domain,
            fixed,
            groups,
            constraint,
            features,
            adapter,
            call_mode,
        )
        if method == "inspect":
            check(not options, "Pass domain and binding options only to inspect_inputs.")
            return r
        if method == "auto":
            method = "shapley" if d.base else "lime"
        functions = {
            "shapley": explain,
            "lime": surrogate,
            "what_if": _response.scenarios,
            "profile": _response.profile,
            "sensitivity": _response.sensitivity,
            "interactions": _response.interactions,
        }
        keys = {
            "shapley": {"mode", "n_permutations"},
            "lime": {"ridge", "width", "n_train", "n_holdout", "repeats"},
            "what_if": {"changes", "goal"},
            "profile": {"feature", "grid", "threshold_delta"},
            "sensitivity": {"feature", "h"},
            "interactions": {"alternatives"},
        }
        check(
            method == "both" or method in functions, "Select auto, shapley, lime, both or profile."
        )
        chosen = ["shapley", "lime"] if method == "both" else [method]
        unknown = set(options) - set.union(*(keys[k] for k in chosen))
        check(not unknown, f"Unexpected options: {sorted(unknown)}")
        valid_design = ({"permutations"} if "shapley" in chosen else set()) | (
            {"train", "holdout"} if "lime" in chosen else set()
        )
        check(
            design is None or isinstance(design, dict) and set(design) <= valid_design,
            "Use a design appropriate to this method.",
        )
        ev = Evaluator(
            d, budget, seed, repeat_check, tolerance, cache, batch, time_limit, target, design
        )
        for k in chosen:
            try:
                functions[k](ev, **{name: v for name, v in options.items() if name in keys[k]})
            except Exception as e:
                _fail(r, k, e)
                if isinstance(e, Issue) and e.code in (
                    "ERR_EVALUATION",
                    "ERR_OUTPUT_SCHEMA",
                    "ERR_NONFINITE",
                    "ERR_CONSTRAINT",
                ):
                    break
        statuses = {v["status"] for v in r.methods.values()}
        r.status = (
            "OK" if statuses == {"OK"} else "PARTIAL" if statuses & {"OK", "PARTIAL"} else "ERROR"
        )
    except Exception as e:
        _fail(r, method, e)
    return r


def peek(f, x, reference=None, *, method="auto", **options):
    """Explain one trusted deterministic call and return a PeekResult.

    The default named call is f(**x). For a sequence passed as f(*x), set
    call_mode="positional". For f(x) use "single". A reference is another
    call. Alternatively, background supplies calls with optional nonnegative
    weights. By default either selects Shapley values. Without a baseline
    the default is exploratory local regression. Choose method="shapley",
    "lime", "both" or "profile" for explicit control.

    Shared options
    --------------
    features maps IDs to lists of names and zero-based indices. An adapter
    provides "get" and "set" functions to read (case, path) and reconstruct
    (case, path, value). Use fixed for IDs held at x and groups to map player
    IDs to disjoint feature lists. Use domain to specify type, min, max,
    levels, values, step, units or scale by ID. The constraint(case) callback
    must return a Boolean. Supply a target class, output key, list of keys
    or callable target(output). The optional batch(cases) replaces f during
    evaluation and returns one raw output per case in order.

    budget=1024 counts cases, including the two initial evaluations when
    repeat_check=True (absolute tolerance=0). cache=True reuses canonical
    inputs in this run. time_limit in seconds applies between calls. Use
    seed=0 or supply an explicit design for replay. Additional options
    follow the selected method. Only use non-mutating functions and callbacks.
    The repeat check cannot certify determinism or protect against side effects.
    Review status, assumptions, limits and diagnostics before using estimates.

    >>> def cost(qty, delivery):
    ...     return 100 + 2 * qty + (10 if delivery == "express" else 0)
    >>> r = peek(cost, x={"qty": 20, "delivery": "express"},
    ...          reference={"qty": 10, "delivery": "standard"})
    >>> r.reference["baseline"], r.values
    ({'value': 120.0}, {'value': 150.0})
    >>> [(a["feature_id"], a["value"]) for a in r.attributions]
    [('qty', 20.0), ('delivery', 10.0)]
    """
    if method not in ("auto", "both", "shapley", "lime", "profile"):
        r = PeekResult()
        _fail(r, method, Issue("ERR_DOMAIN", "Select auto, shapley, lime, both or profile."))
        return r
    return _run(f, x, reference, method=method, **options)


def inspect_inputs(f, x, **options):
    """Inspect binding and input_schema in a PeekResult without calling f.

    Arguments f and x, reference or background, domain and binding options
    follow peek. User adapters and constraints can run. Output is unknown.

    >>> inspect_inputs(lambda a: a, {"a": 2}).input_schema["a"]["type"]
    'integer'
    """
    allowed = {
        "reference",
        "background",
        "weights",
        "domain",
        "fixed",
        "groups",
        "constraint",
        "features",
        "adapter",
        "call_mode",
    }
    if set(options) - allowed:
        r = PeekResult()
        _fail(
            r, "inspect", Issue("ERR_DOMAIN", "Use only domain and binding options for inspection.")
        )
        return r
    return _run(f, x, method="inspect", **options)


def shapley(f, x, reference=None, *, mode="auto", n_permutations=32, **options):
    """Attribute f at x relative to a fixed reference or weighted background.

    See peek for shared options. The result.attributions table holds each
    player's mean contribution. Hybrids may break input dependencies. Choose
    mode="exact" or "permutation". Auto enumerates at most eight players
    when budget permits. n_permutations counts complete sampled paths.
    For replay supply design={"permutations": [order1, order2, ...]} with
    lists of player IDs. Supplied paths have no independent sampling SE.

    >>> r = shapley(lambda a: 2*a, {"a": 3}, reference={"a": 1})
    >>> r.attributions[0]["value"]
    4.0
    """
    return _run(
        f, x, reference, method="shapley", mode=mode, n_permutations=n_permutations, **options
    )


def local_surrogate(f, x, *, ridge=1e-8, width=1, n_train=64, n_holdout=16, repeats=1, **options):
    """Fit local linear models for f near x and return a PeekResult.

    The local_surrogate table reports scaled coefficients and contrasts.
    Settings ridge and width control slope penalty and kernel width.
    n_train and n_holdout are desired sample sizes. repeats adds coefficient
    dispersion across independent random designs. Supply a design mapping
    with train and holdout calls for one fixed fit. See peek for shared
    options. A reference can supply observed bounds. Always check holdout
    fidelity before interpreting coefficients.

    >>> r = local_surrogate(lambda a: a, {"a": 2.0}, ridge=0)
    >>> round(r.methods["lime"]["r2"]["value"], 6)
    1.0
    """
    return _run(
        f,
        x,
        method="lime",
        ridge=ridge,
        width=width,
        n_train=n_train,
        n_holdout=n_holdout,
        repeats=repeats,
        **options,
    )


def what_if(f, x, changes, *, goal=None, **options):
    """Return a PeekResult with scenarios for explicit changes to x.

    Each entry in changes maps feature IDs to new values. The optional
    goal(scalar) predicate marks matches per target. Other options follow
    peek. Deltas compare f at supplied candidates with f at x only.

    >>> what_if(lambda a: a, {"a": 2}, [{"a": 4}]).scenarios[0]["delta"]
    2.0
    """
    return _run(f, x, method="what_if", changes=changes, goal=goal, **options)


def profile(f, x, feature, grid=None, *, threshold_delta=None, **options):
    """Return a PeekResult with profiles for f varying one feature or group.

    Supply a grid or use a short domain-based grid including x. A positive
    threshold_delta flags adjacent numeric changes in jumps. These brackets
    cannot establish discontinuities. Other options follow peek.

    >>> r = profile(lambda a: a*a, {"a": 1}, "a", grid=[1, 2])
    >>> [row["value"] for row in r.profiles]
    [1.0, 4.0]
    """
    return _run(
        f,
        x,
        method="profile",
        feature=feature,
        grid=grid,
        threshold_delta=threshold_delta,
        **options,
    )


def sensitivity(f, x, feature, h=None, **options):
    """Return finite differences or discrete contrasts of f around x.

    Supply a positive h for a continuous feature. Inspect the side used in
    result.sensitivity and check sensitivity to h at possible kinks.
    Discrete steps and categorical alternatives come from
    the domain. See peek for shared options.

    >>> sensitivity(lambda a: a*a, {"a": 2.0}, "a", h=0.5).sensitivity[0]["derivative"]
    4.0
    """
    return _run(f, x, method="sensitivity", feature=feature, h=h, **options)


def interactions(f, x, alternatives, **options):
    """Compute one pair contrast in a PeekResult interactions table.

    Map two players to alternatives. The contrast is joint output minus
    both single outputs plus f at x. It applies to these four calls only.
    See peek for shared options.

    >>> r = interactions(lambda a,b: a*b, {"a": 0, "b": 0}, {"a": 2, "b": 3})
    >>> r.interactions[0]["value"]
    6.0
    """
    return _run(f, x, method="interactions", alternatives=alternatives, **options)


def importance(f, cases, reference=None, *, target_weights=None, **options):
    """Aggregate absolute Shapley contributions to f over explicit cases.

    Use a common reference or background and optionally nonnegative
    target_weights for the cases. Other options follow shapley, with one
    overall evaluation budget. The PeekResult importance table requires
    complete coverage and describes this set of cases only.

    >>> r = importance(lambda a: a, [{"a": -1}, {"a": 3}], {"a": 0})
    >>> r.importance[0]["value"]
    2.0
    """
    return _response.aggregate(f, cases, reference, target_weights, options)

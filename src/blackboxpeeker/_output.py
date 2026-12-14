"""Selection and stable output contracts."""

from collections.abc import Mapping
from enum import Enum
from math import isfinite
import numpy as np
from ._result import check, Issue


def scalar_type(v):
    if isinstance(v, (str, Enum)):
        return "class"
    if isinstance(v, (bool, np.bool_)):
        return "boolean"
    if isinstance(v, (int, float, np.integer, np.floating)):
        return "numeric"
    return (type(v), getattr(v, "shape", None))


def select(ev, out):
    r, target = ev.r, ev.target
    code = "ERR_OUTPUT_SCHEMA" if r.targets else "ERR_OUTPUT_TARGET"
    if callable(target):
        if isinstance(out, Mapping):
            raw = (type(out), tuple((k, scalar_type(v)) for k, v in out.items()))
        elif isinstance(out, (list, tuple)):
            raw = (type(out), len(out), tuple(scalar_type(v) for v in out))
        else:
            raw = scalar_type(out)
        if r.targets:
            check(raw == ev.raw_schema, "Keep raw output names, shapes and types stable.", code)
        ev.raw_schema = raw
        try:
            out = target(out)
        except Exception as e:
            raise Issue(code, f"Check output selector: {e}") from e
        target = None
    signature = (
        tuple((k, scalar_type(v)) for k, v in out.items())
        if isinstance(out, Mapping)
        else scalar_type(out)
    )
    if r.targets:
        check(
            signature == ev.signature,
            "Return stable output names, shapes and types.",
            "ERR_OUTPUT_SCHEMA",
        )
    ev.signature = signature
    if isinstance(out, Mapping):
        names = (
            list(out) if target is None else [target] if isinstance(target, str) else list(target)
        )
        help_text = f"Choose numeric or Boolean keys from {list(out)} or use a selector."
        check(
            names
            and len(set(names)) == len(names)
            and all(isinstance(k, str) and k in out for k in names),
            help_text,
            code,
        )
        values = [out[k] for k in names]
        check(all(scalar_type(v) in ("numeric", "boolean") for v in values), help_text, code)
    else:
        names = ["value"]
        if signature == "class":
            check(isinstance(target, (str, Enum)), "Supply the target class label.", code)
            values = [out == target]
            ev.label = out
            r.metadata.update(target_class=target)
        else:
            check(
                signature in ("numeric", "boolean") and target in (None, "value"),
                "Return a finite scalar, named record or use a selector function.",
                code,
            )
            values = [out]
    check(all(isfinite(v) for v in values), "Return finite outputs.", "ERR_NONFINITE")
    r.targets = names
    r.output_schema = {
        k: ("indicator" if signature == "class" else scalar_type(v)) for k, v in zip(names, values)
    }
    return np.array(values, float)

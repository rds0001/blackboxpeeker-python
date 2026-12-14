"""Path traversal and reconstruction without mutating input objects."""

from collections.abc import Mapping
from copy import copy
from dataclasses import is_dataclass, replace
import inspect
import sys
import numpy as np
from ._result import check, Issue


def frame(obj):
    """Recognize loaded pandas frames and subclasses without importing pandas."""
    pandas = sys.modules.get("pandas")
    return isinstance(obj, getattr(pandas, "DataFrame", ()))


def sequence(obj):
    return isinstance(obj, (list, tuple, np.ndarray))


def read(obj, path):
    while path:
        k, *path = path
        if frame(obj):
            check(
                len(path) == 1
                and isinstance(k, str)
                and type(path[0]) is int
                and obj.columns.is_unique,
                "Select one unique table column by name followed by a row index.",
            )
            return obj[k].iloc[path[0]]
        if isinstance(obj, Mapping):
            check(isinstance(k, str), "Use string keys for mappings.")
            obj = obj[k]
        elif is_dataclass(obj):
            obj = getattr(obj, k)
        elif isinstance(obj, np.matrix):
            check(len(path) == 1, "Select matrix row and column.")
            return obj[k, path[0]]
        else:
            check(sequence(obj) and type(k) is int, "Use an adapter for custom types.")
            obj = obj[k]
    return obj


def write(obj, path, value):
    if not path:
        return value
    k, *tail = path
    if frame(obj):
        out = obj.copy()
        out.iat[tail[0], obj.columns.get_loc(k)] = value
        check(out.dtypes.equals(obj.dtypes), "Replacement changes table dtype.")
    elif isinstance(obj, np.ndarray):
        out = obj.copy()
        out[tuple(path)] = value
    elif is_dataclass(obj):
        out = replace(obj, **{k: write(getattr(obj, k), tail, value)})
    elif isinstance(obj, tuple):
        items = list(obj)
        items[k] = write(items[k], tail, value)
        out = type(obj)(*items) if hasattr(obj, "_fields") else tuple(items)
    else:
        check(isinstance(obj, (list, dict)), "Supply an adapter for immutable custom records.")
        out = copy(obj)
        out[k] = write(obj[k], tail, value)
    return out


class Binding:
    def __init__(self, f, x, mode, features, adapter):
        self.f = f
        code = "ERR_AMBIGUOUS_CALL"
        help_text = "Select named, positional (sequence) or single (one argument) call_mode."
        check(callable(f), "Supply a callable.", code)
        auto = mode == "auto"
        if auto:
            check(isinstance(x, Mapping), help_text, code)
            mode = "named"
        check(
            mode == "single"
            or mode == "named"
            and isinstance(x, Mapping)
            or mode == "positional"
            and sequence(x),
            help_text,
            code,
        )
        self.mode = mode
        try:
            sig = inspect.signature(f)
        except (TypeError, ValueError):
            check(not auto, help_text, code)
        else:
            try:
                args, kwargs = self.args(x)
                sig.bind(*args, **kwargs)
            except TypeError as e:
                raise Issue(code, f"{e}. {help_text}") from e
        self.get, self.put = (read, write) if adapter is None else (adapter["get"], adapter["set"])
        check(callable(self.get) and callable(self.put), "Adapter needs get and set callbacks.")
        if features is None:
            if isinstance(x, Mapping):
                features = {k: [k] for k in x}
            elif sequence(x) and getattr(x, "ndim", 1) == 1:
                features = {str(i): [i] for i in range(len(x))}
            else:
                features = {"value": []}
        check(isinstance(features, Mapping), "Supply a feature-to-path mapping.")
        self.paths = {}
        for name, path in features.items():
            check(
                isinstance(name, str)
                and name
                and isinstance(path, (list, tuple))
                and all(isinstance(p, str) or type(p) is int and p >= 0 for p in path),
                "Use nonempty feature names and lists of names or zero-based indices.",
            )
            for other in self.paths.values():
                n = min(len(other), len(path))
                check(list(path[:n]) != other[:n], "Feature paths must not overlap.")
            self.paths[name] = list(path)

    def args(self, z):
        if self.mode == "named":
            return (), z
        return (z if self.mode == "positional" else (z,)), {}

    def invoke(self, z):
        args, kwargs = self.args(z)
        return self.f(*args, **kwargs)

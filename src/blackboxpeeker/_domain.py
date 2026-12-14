"""Feature domains, reference projection and call preparation."""

from datetime import date, datetime, timedelta
from enum import Enum
from collections.abc import Mapping
import math
import numpy as np
from ._adapter import Binding, frame, read
from ._result import check, Issue


def normalize(weights, n):
    if weights is None:
        weights = [1] * n
    check(
        n and len(weights) == n and all(math.isfinite(w) and w >= 0 for w in weights),
        "Supply one finite non-negative weight per case.",
    )
    total = sum(map(float, weights))
    check(math.isfinite(total) and total > 0, "Weights must have a finite positive sum.")
    return [float(w) / total for w in weights]


def kind(v):
    if isinstance(v, Enum):
        return "nominal"
    if isinstance(v, (bool, np.bool_)):
        return "boolean"
    if isinstance(v, (int, np.integer)) and not isinstance(v, np.timedelta64):
        return "integer"
    if isinstance(v, (float, np.floating)) and math.isfinite(v):
        return "continuous"
    if isinstance(v, str):
        return "nominal"
    if isinstance(v, datetime):
        return "time"
    if isinstance(v, date):
        return "date"
    if isinstance(v, timedelta):
        return "duration"
    return "opaque"


def table_cases(table):
    check(table.columns.is_unique, "Use unique columns for background.")
    return [{k: table[k].iloc[i] for k in table.columns} for i in range(len(table))]


def categorical(obj, path):
    if len(path) >= 2:
        try:
            parent = read(obj, path[:-2])
            if frame(parent):
                dtype = parent[path[-2]].dtype
                if hasattr(dtype, "categories"):
                    return list(dtype.categories), dtype.ordered
        except (TypeError, KeyError, AttributeError, Issue):
            pass
    return None, False


class Field:
    def __init__(self, name, path, x, examples, spec, fixed, declared):
        self.name, self.x = name, x
        check(
            not set(spec)
            - set("type min max values levels ordered step scale fixed group units".split()),
            f"Unknown domain fields for {name}.",
        )
        levels, ordered = declared
        self.native = kind(x)
        self.temporal = self.native in ("time", "date", "duration")
        self.numeric = self.native in ("integer", "continuous")
        self.unit = None
        if self.temporal and "step" in spec and "units" in spec:
            check(
                spec["units"]
                in ("days", "seconds", "minutes", "hours", "weeks", "milliseconds", "microseconds"),
                "Declare fixed time units such as days or seconds.",
            )
            self.unit = timedelta(**{spec["units"]: 1})
            check(
                self.native != "date" or self.unit.days > 0, "Use days or weeks with date values."
            )
        infer = self.native
        if levels is not None or spec.get("ordered") or ordered:
            infer = "ordinal" if ordered or spec.get("ordered") else "nominal"
        elif self.numeric and "values" in spec:
            infer = "discrete_numeric"
        self.type = spec.get("type", infer)
        check(
            self.type in ("fixed", self.native, infer)
            or self.type == "ordinal"
            and self.native == "nominal"
            or self.type == "discrete_numeric"
            and self.numeric,
            f"Domain type for {name} conflicts with {self.native}.",
        )
        check(
            type(spec.get("fixed", False)) is bool and type(spec.get("ordered", False)) is bool,
            "Use Boolean fixed and ordered flags.",
        )
        self.fixed = bool(
            fixed
            or spec.get("fixed")
            or self.type in ("fixed", "opaque")
            or self.temporal
            and self.unit is None
        )
        self.quant = self.type in ("continuous", "integer", "time", "date", "duration")
        self.step = spec.get("step", 1 if self.native == "integer" else None)
        if self.step is not None:
            check(
                self.numeric or self.unit is not None,
                f"Declare time units or remove step for {name}.",
            )
            check(
                self.step > 0
                and math.isfinite(self.step)
                and (self.native not in ("date", "integer") or self.step == int(self.step)),
                f"Use a legal positive step for {name}.",
            )
        self.lo, self.hi = spec.get("min"), spec.get("max")
        self.scale = spec.get("scale")
        check(
            self.scale is None or self.scale > 0 and math.isfinite(self.scale),
            f"Use a positive scale for {name}.",
        )
        if self.lo is not None or self.hi is not None:
            check(self.numeric or self.temporal, f"Bounds need a quantitative {name}.")
            if self.lo is not None:
                self.lo = self.coerce(self.lo)
            if self.hi is not None:
                self.hi = self.coerce(self.hi)
        if not self.fixed:
            examples = [self.coerce(v) for v in examples]
        else:
            examples = []
        explicit = spec.get("values", spec.get("levels"))
        check(not ("values" in spec and "levels" in spec), f"Choose values or levels for {name}.")
        check(
            not self.numeric or "levels" not in spec or levels is not None,
            f"Use values for numeric {name}.",
        )
        self.levels = None
        origin = "unknown"
        if explicit is not None:
            check(
                not isinstance(explicit, str) and len(explicit) > 0,
                f"Supply allowed values for {name}.",
            )
            self.levels = [self.coerce(v) for v in explicit]
            check(len(set(self.levels)) == len(self.levels), f"Remove duplicate levels for {name}.")
            check(
                levels is None or all(v in levels for v in self.levels),
                f"Unknown native levels for {name}.",
            )
            origin = "explicit"
        elif levels is not None or isinstance(x, Enum) or self.native == "boolean":
            self.levels = (
                levels
                if levels is not None
                else list(type(x))
                if isinstance(x, Enum)
                else [False, True]
            )
            origin = "declared_type"
        elif self.type in ("nominal", "ordinal"):
            self.levels = list(dict.fromkeys([x, *examples]))
            origin = "observed"
        check(
            self.type != "discrete_numeric" or self.levels is not None, f"Supply values for {name}."
        )
        check(
            self.type != "ordinal" or origin in ("explicit", "declared_type"),
            f"Declare ordered levels for {name}.",
        )
        self.open_levels = origin == "observed"
        self.validate(x)
        for v in self.levels or []:
            self.validate(v)
        for v in examples:
            self.validate(v)
        self.left = self.right = 0
        source = "explicit" if self.scale is not None else "unknown"
        if self.quant and not self.fixed:
            observed = [self.diff(v) for v in [x, *examples]]
            lower = self.diff(self.lo) if self.lo is not None else None
            upper = self.diff(self.hi) if self.hi is not None else None
            if self.scale is None:
                if max(observed) > min(observed):
                    self.scale = max(observed) - min(observed)
                    source = "observed"
                elif upper is not None and lower is not None:
                    self.scale = upper - lower
                    source = "explicit"
                elif self.temporal:
                    self.scale = self.step
                    source = "explicit"
                elif x != 0:
                    self.scale = max(abs(float(x)) * 0.1, self.step or 0)
                    source = "heuristic"
            if self.scale:
                self.left = max(
                    -self.scale,
                    lower
                    if lower is not None
                    else min(observed)
                    if examples and source != "explicit"
                    else -self.scale,
                )
                self.right = min(
                    self.scale,
                    upper
                    if upper is not None
                    else max(observed)
                    if examples and source != "explicit"
                    else self.scale,
                )
                if isinstance(x, np.integer):
                    limits = np.iinfo(type(x))
                    self.left = max(self.left, int(limits.min) - int(x))
                    self.right = min(self.right, int(limits.max) - int(x))
        self.schema = dict(
            path=path,
            type=self.type,
            native_type=type(x).__name__,
            fixed=self.fixed,
            missing="None"
            if x is None
            else "NaN"
            if isinstance(x, (float, np.floating)) and math.isnan(x)
            else None,
            interval=[self.move(self.left), self.move(self.right)]
            if self.quant and self.scale and not self.fixed and self.native != "integer"
            else None,
            levels=self.levels,
            scale=self.scale,
            min=self.lo,
            max=self.hi,
            step=self.step,
            units=spec.get("units"),
            provenance={
                "type": "explicit" if "type" in spec else "declared_type",
                "levels": origin,
                "scale": source,
                "min": "explicit" if self.lo is not None else "unknown",
                "max": "explicit" if self.hi is not None else "unknown",
            },
        )

    def coerce(self, v):
        msg = f"Use {self.native} values compatible with {self.name}."
        native = kind(v)
        check(native == self.native or self.native == "continuous" and native == "integer", msg)
        if self.native == "time":
            check(self.x.tzinfo == v.tzinfo, msg)
        if self.native == "nominal":
            check(
                isinstance(v, type(self.x))
                or isinstance(self.x, str)
                and isinstance(v, str)
                and not isinstance(self.x, Enum),
                msg,
            )
        if self.numeric or self.native == "boolean":
            if isinstance(self.x, np.integer):
                limits = np.iinfo(type(self.x))
                check(limits.min <= v <= limits.max, msg)
            value = type(self.x)(v)
            check(value == v and kind(value) == self.native, msg)
            return value
        return v

    def diff(self, v):
        if self.temporal:
            return (v - self.x) / self.unit
        if self.native == "integer":
            return int(v) - int(self.x)
        return float(v) - float(self.x)

    def move(self, delta):
        if self.temporal:
            return self.x + self.unit * float(delta)
        if self.native == "integer":
            return self.coerce(int(self.x) + int(delta))
        return type(self.x)(float(self.x) + delta)

    def validate(self, v):
        if self.native == "opaque":
            return
        self.coerce(v)
        check(
            (self.open_levels or self.levels is None or v in self.levels)
            and (self.lo is None or v >= self.lo)
            and (self.hi is None or v <= self.hi),
            f"Use allowed values for {self.name}.",
        )
        if self.step and not self.fixed:
            steps = (self.diff(v) - (self.diff(self.lo) if self.lo is not None else 0)) / self.step
            check(abs(steps - round(steps)) < 1e-8, f"Respect step for {self.name}.")


class Domain(Binding):
    def __init__(
        self,
        r,
        f,
        x,
        reference=None,
        background=None,
        weights=None,
        domain=None,
        fixed=None,
        groups=None,
        constraint=None,
        features=None,
        adapter=None,
        call_mode="auto",
    ):
        super().__init__(f, x, call_mode, features, adapter)
        self.x, self.r, self.constraint = x, r, constraint
        r.metadata.update(call_mode=self.mode)
        check(reference is None or background is None, "Choose a reference or a background.")
        check(background is not None or weights is None, "Weights require background.")
        if frame(background):
            check(self.mode == "named", "Use table background for named scalar arguments.")
            background = table_cases(background)
        base = (
            list(background)
            if background is not None
            else ([reference] if reference is not None else [])
        )
        check(background is None or base, "Supply a nonempty background.")
        self.weights = normalize(weights, len(base)) if base else []
        r.reference.update(
            kind="background" if background is not None else "fixed" if base else "none",
            weights=self.weights,
        )
        domain = domain or {}
        fixed = set([fixed] if isinstance(fixed, str) else fixed or [])
        check(
            (set(domain) | fixed) <= self.paths.keys(),
            "Use known feature IDs for domain and fixed.",
        )
        check(
            all(not isinstance(v, str) for v in (groups or {}).values()),
            "Use lists of group members.",
        )
        groups = {k: list(v) for k, v in (groups or {}).items()}
        self.fields = {}
        for name, path in self.paths.items():
            spec = domain.get(name, {})
            if "group" in spec:
                groups.setdefault(spec["group"], []).append(name)
            try:
                v = self.get(x, path)
            except (KeyError, AttributeError, IndexError, TypeError) as e:
                raise Issue(
                    "ERR_UNSUPPORTED_INPUT", f"Check feature path for {name} or supply an adapter."
                ) from e
            examples = (
                []
                if name in fixed
                or spec.get("fixed")
                or spec.get("type") == "fixed"
                or kind(v) == "opaque"
                else [self.get(b, path) for b in base]
            )
            field = Field(
                name,
                path,
                v,
                examples,
                spec,
                name in fixed,
                categorical(x, path) if adapter is None else (None, False),
            )
            self.fields[name] = field
            r.input_schema[name] = field.schema
            if field.type == "nominal" and not field.fixed and len(field.levels) == 1:
                r._note("WARN_UNKNOWN_LEVELS", f"Supply levels for {name} to explore alternatives.")
            if field.temporal and field.unit is None:
                r.assumptions.append(f"{name} held fixed. Declare step and units to vary it.")
        self.players = {}
        active = {k for k, v in self.fields.items() if not v.fixed}
        membership = {}
        for name, ids in groups.items():
            check(
                isinstance(name, str)
                and name
                and name not in self.fields
                and ids
                and len(ids) == len(set(ids))
                and set(ids) <= active - membership.keys(),
                "Supply disjoint groups of active features with distinct names.",
            )
            for k in ids:
                membership[k] = name
                r.input_schema[k]["group"] = name
        for k in self.fields:
            if k in active:
                group = membership.get(k, k)
                self.players[group] = groups.get(group, [k])
        if not active:
            r.assumptions.append(
                "All inputs are fixed. Supply active features and a usable domain."
            )
        if base:
            r.assumptions.append("Fixed and unselected fields retain their values from x.")
        self.validate(x)
        self.base = [self.project(b) for b in base]

    def validate(self, z):
        if self.constraint is not None:
            try:
                valid = self.constraint(z)
            except Exception as e:
                raise Issue("ERR_CONSTRAINT", f"Check constraint callback: {e}") from e
            check(
                isinstance(valid, (bool, np.bool_)),
                "Return a Boolean from constraint.",
                "ERR_CONSTRAINT",
            )
            check(valid, "Input violates constraint. Supply a legal case.")

    def values(self, z):
        return {k: self.get(z, self.paths[k]) for k, f in self.fields.items() if not f.fixed}

    def change(self, changes):
        check(isinstance(changes, Mapping), "Supply a feature-value mapping.")
        for members in self.players.values():
            check(
                not changes.keys() & set(members) or set(members) <= changes.keys(),
                "Change all members of a group together.",
            )
        z = self.x
        for k, v in changes.items():
            check(
                k in self.fields and not self.fields[k].fixed,
                f"Select an active feature instead of {k}.",
            )
            field = self.fields[k]
            v = field.coerce(v)
            field.validate(v)
            z = self.put(z, self.paths[k], v)
        for k, v in changes.items():
            actual = self.get(z, self.paths[k])
            check(
                actual == v and type(actual) is type(self.fields[k].x),
                f"Use reversible values for {k}.",
                "ERR_UNSUPPORTED_INPUT",
            )
        self.validate(z)
        return z

    def project(self, b):
        return self.change(self.values(b))

    def hybrid(self, b, coalition):
        return self.change(
            {
                k: self.get(b, self.paths[k])
                for name, ids in self.players.items()
                if name not in coalition
                for k in ids
            }
        )

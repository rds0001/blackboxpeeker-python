"""Public result and structured diagnostics."""

from dataclasses import dataclass, field, fields
from datetime import date, timedelta
from enum import Enum
from math import isfinite
import numpy as np


class Issue(Exception):
    """An expected input, method or user-code failure."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def check(condition, message, code="ERR_DOMAIN"):
    if not condition:
        raise Issue(code, message)


_TABLES = (
    "attributions",
    "local_surrogate",
    "scenarios",
    "profiles",
    "jumps",
    "sensitivity",
    "interactions",
    "importance",
)


def _plain(obj):
    if isinstance(obj, Enum):
        return obj.name
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, timedelta):
        return {"seconds": obj.total_seconds()}
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()
    if isinstance(obj, (list, tuple)):
        return [_plain(item) for item in obj]
    if isinstance(obj, dict) and all(isinstance(k, str) for k in obj):
        return {k: _plain(v) for k, v in obj.items()}
    if obj is None or isinstance(obj, (str, bool, int)) or isinstance(obj, float) and isfinite(obj):
        return obj
    raise TypeError(f"Cannot export a {type(obj).__name__} or non-finite value as plain JSON")


@dataclass
class PeekResult:
    """One run in native form, with tables, diagnostics and replay details.

    Obtain with peek or a specific analysis. Inspect status and diagnostics
    before using numbers. Values are on each selected output's own scale.

    >>> from blackboxpeeker import peek
    >>> peek(lambda a: a, {"a": 2}, {"a": 0}).values
    {'value': 2.0}
    """

    schema_version: str = "1"
    status: str = "OK"
    input_schema: dict = field(default_factory=dict)
    output_schema: dict = field(default_factory=dict)
    targets: list = field(default_factory=list)
    values: dict = field(default_factory=dict)
    reference: dict = field(default_factory=lambda: dict(kind="none", baseline={}))
    methods: dict = field(default_factory=dict)
    diagnostics: list = field(default_factory=list)
    assumptions: list = field(default_factory=list)
    limits: list = field(
        default_factory=lambda: ["Only tested inputs are covered. Effects are not causal."]
    )
    evaluation_stats: dict = field(default_factory=dict)
    design: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=lambda: {"version": "0.1.0"})
    attributions: list = field(default_factory=list)
    local_surrogate: list = field(default_factory=list)
    scenarios: list = field(default_factory=list)
    profiles: list = field(default_factory=list)
    jumps: list = field(default_factory=list)
    sensitivity: list = field(default_factory=list)
    interactions: list = field(default_factory=list)
    importance: list = field(default_factory=list)

    def _note(self, code, message):
        row = dict(code=code, message=str(message))
        if row not in self.diagnostics:
            self.diagnostics.append(row)

    def summary(self):
        """Return a short text report, e.g. print(result.summary())."""
        s = self.evaluation_stats
        lines = [
            f"blackboxpeeker {self.status} | {self.reference['kind']} reference | "
            f"{s.get('calls', 0)}/{s.get('budget', '-')} calls",
            f"Output {self.values}",
        ]
        if self.reference["baseline"]:
            lines.append(f"Baseline {self.reference['baseline']}")
        for row in self.attributions[:8]:
            lines.append(
                f"{row['target_id']} | {row['feature_id']} {row['value']:+.6g} ({row['estimate_kind']})"
            )
        for key, method in self.methods.items():
            lines.append(
                f"{key} {method.get('status', '')} "
                + " ".join(
                    f"{k}={method[k]}"
                    for k in (
                        "residual",
                        "n_permutations",
                        "coverage",
                        "r2",
                        "rmse",
                        "holdout_status",
                    )
                    if k in method
                )
            )
        for table in _TABLES[2:]:
            if rows := getattr(self, table):
                lines.append(f"{table} ({len(rows)} rows) {rows[0]}")
        lines.extend(self.assumptions + self.limits)
        lines.extend(f"{d['code']} {d['message']}" for d in self.diagnostics)
        return "\n".join(lines)

    __str__ = summary

    def to_dict(self):
        """Return JSON-compatible data, e.g. json.dumps(result.to_dict()).

        Unsupported custom records or non-finite values raise TypeError.
        """
        return {f.name: _plain(getattr(self, f.name)) for f in fields(self)}

    def plot(self, table="attributions", target=None):
        """Plot a single target with optional matplotlib and return its axes.

        Use result.plot('profiles', target='value') for a one-feature profile.
        """
        from ._plot import plot

        return plot(self, table, target)


def as_table(result, table="attributions"):
    """Return records from a PeekResult table, including their native values.

    Choose attributions, local_surrogate, scenarios, profiles, jumps,
    sensitivity, interactions or importance. Check result.status for coverage.

    >>> from blackboxpeeker import peek
    >>> as_table(peek(lambda a: a, {"a": 2}, {"a": 1}))[0]["value"]
    1.0
    """
    if table not in _TABLES:
        raise ValueError(f"Choose one of {_TABLES}")
    return [dict(row) for row in getattr(result, table)]

"""One case budget and one selected output schema per run."""

from time import monotonic
from struct import pack
import math
import numpy as np
from ._output import select
from ._result import check, Issue


def key(z):
    if isinstance(z, dict) and type(z) is dict:
        items = tuple((key(k), key(v)) for k, v in z.items())
        if all(a is not None and b is not None for a, b in items):
            return dict, items
    if type(z) in (tuple, list):
        items = tuple(key(v) for v in z)
        if None not in items:
            return type(z), items
    if type(z) in (int, bool, str, bytes, type(None)):
        return type(z), z
    if isinstance(z, np.generic) and z.dtype.kind in "biufU":
        return type(z), z.tobytes()
    if type(z) is float:
        return float, pack("!d", z)


class Evaluator:
    def __init__(
        self,
        d,
        budget=1024,
        seed=0,
        repeat_check=True,
        tolerance=0,
        cache=True,
        batch=None,
        time_limit=None,
        target=None,
        design=None,
    ):
        self.d, self.r = d, d.r
        self.start = monotonic()
        self.limit = time_limit
        self.stats = d.r.evaluation_stats
        self.stats.update(
            calls=0, cache_hits=0, budget=budget, repeatability="disabled", rejected=0, log=[]
        )
        check(type(budget) is int and budget > 0, "Use a positive integer budget.", "ERR_BUDGET")
        check(tolerance >= 0 and math.isfinite(tolerance), "Choose a finite nonnegative tolerance.")
        check(
            time_limit is None or time_limit > 0 and math.isfinite(time_limit),
            "Supply a positive time_limit.",
        )
        check(
            type(seed) is int
            and seed >= 0
            and type(cache) is bool
            and type(repeat_check) is bool
            and (batch is None or callable(batch)),
            "Check seed, flags and batch callback.",
        )
        self.rng = np.random.default_rng(seed)
        self.r.metadata.update(
            seed=seed,
            cache=cache,
            tolerance=tolerance,
            batch=batch is not None,
            repeat_check=repeat_check,
            time_limit=time_limit,
        )
        self.cache = {} if cache else None
        self.batch, self.target = batch, target
        self.design = design if design is not None else {}
        self.original = self.evaluate([d.x])[0]
        if self.cache is not None and not self.cache:
            self.r.metadata["cache"] = False
            self.r.assumptions.append("Cache unavailable for this input structure.")
        self.r.values = dict(zip(self.r.targets, self.original.tolist()))
        if any(v in ("indicator", "boolean") for v in self.r.output_schema.values()):
            self.r.assumptions.append("Class and Boolean targets are 0/1 indicators.")
        if repeat_check:
            self.stats["repeatability"] = "failed"
            label = getattr(self, "label", None)
            second = self.evaluate([d.x], fresh=True)[0]
            allowed = [
                tolerance if kind == "numeric" else 0 for kind in self.r.output_schema.values()
            ]
            check(
                label == getattr(self, "label", None)
                and np.all(np.abs(second - self.original) <= allowed),
                "Repeated outputs differ. Use a deterministic wrapper.",
                "ERR_NONDETERMINISTIC",
            )
            self.stats["repeatability"] = "passed"

    @property
    def remaining(self):
        return self.stats["budget"] - self.stats["calls"]

    def evaluate(self, cases, fresh=False):
        rows = [None] * len(cases)
        pending = []
        for i, z in enumerate(cases):
            self.d.validate(z)
            k = key(z) if self.cache is not None else None
            if k is not None and not fresh and k in self.cache:
                self.stats["cache_hits"] += 1
                rows[i] = self.cache[k]
            elif self.batch is None:
                self.call([(i, z, k)], rows)
            else:
                pending.append((i, z, k))
        if pending:
            check(
                len(pending) <= self.remaining,
                "Increase budget for complete evaluations.",
                "ERR_BUDGET",
            )
            self.call(pending, rows)
        return np.array(rows)

    def call(self, entries, rows):
        check(
            self.limit is None or monotonic() - self.start < self.limit,
            "Increase time_limit between calls.",
            "ERR_BUDGET",
        )
        check(
            len(entries) <= self.remaining,
            "Increase budget for complete evaluations.",
            "ERR_BUDGET",
        )
        self.stats["calls"] += len(entries)
        log = [{"case": z, "status": "ERR_EVALUATION"} for _, z, _ in entries]
        self.stats["log"].extend(log)
        try:
            outputs = (
                self.batch([z for _, z, _ in entries])
                if self.batch is not None
                else [self.d.invoke(entries[0][1])]
            )
        except Exception as e:
            raise Issue("ERR_EVALUATION", f"Check your function: {e}") from e
        for record in log:
            record["status"] = "ERR_OUTPUT_SCHEMA"
        check(
            isinstance(outputs, (list, tuple, np.ndarray))
            and getattr(outputs, "ndim", 1) > 0
            and len(outputs) == len(entries),
            "Batch must return one output per requested case.",
            "ERR_OUTPUT_SCHEMA",
        )
        for (i, z, k), out, record in zip(entries, outputs, log):
            try:
                rows[i] = select(self, out)
            except Issue as e:
                record.update(status=e.code)
                raise
            record.update(status="OK", values=rows[i].tolist())
            if k is not None:
                self.cache[k] = rows[i]

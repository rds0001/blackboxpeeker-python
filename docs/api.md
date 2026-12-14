# Call and result reference

Import the functions below from `blackboxpeeker`. Run `examples/guide.py` for a complete session. All analyses return a `PeekResult`. Call only trusted, repeatable functions, including callbacks. The library cannot isolate side effects or interrupt a running call.

## Pick an analysis

| Call | Result and interpretation |
| --- | --- |
| `inspect_inputs(f, x, **inputs)` | Check `input_schema` without evaluating `f`. Input accessors and constraints may run. |
| `peek(f, x, reference=None, method="auto", **options)` | With a reference or background, choose Shapley. Otherwise fit a local surrogate. Select `"shapley"`, `"lime"`, `"both"` or `"profile"` explicitly. With both, Shapley runs first and shares the budget. |
| `shapley(f, x, reference=None, mode="auto", n_permutations=32, **options)` | `attributions` allocates the difference to the fixed or weighted baseline. `mode="exact"` requires sufficient budget for all coalitions. `mode="permutation"` samples complete player orders. Automatic enumeration is limited to eight players. |
| `local_surrogate(f, x, ridge=1e-8, width=1, n_train=64, n_holdout=16, repeats=1, **options)` | `local_surrogate` gives the intercept and scaled slopes or level contrasts. `methods["lime"]` includes fidelity, rank, effective sample size and conditioning. With repeated designs, inspect coefficient spread and ranks. |
| `what_if(f, x, changes, goal=None, **options)` | `scenarios` reports candidate outputs and changes from `x`. Pass a list of dictionaries of feature replacements. Optionally supply a Boolean predicate on each scalar output. Use `match` to filter by goal. Indices start at zero. |
| `profile(f, x, feature, grid=None, threshold_delta=None, **options)` | `profiles` includes the original point. Use a list of alternatives or derive a small grid from the domain. A positive absolute difference threshold records numeric brackets in `jumps`. |
| `sensitivity(f, x, feature, h=None, **options)` | `sensitivity` reports the finite difference for a positive continuous step `h`. At a boundary it can use one side. Elasticity requires nonzero input and output and interpretable ratios. Discrete alternatives use contrasts. |
| `interactions(f, x, alternatives, **options)` | Pass a dictionary with two replacement values. `interactions` gives the joint response minus the two separately changed responses plus the original value. |
| `importance(f, cases, reference=None, target_weights=None, **options)` | For complete calls and a common baseline, `importance` averages absolute contributions per output. Nonnegative case weights default to equal mass. Check coverage before interpreting this sample summary. |

## Describe one call

The normal `x` is a dictionary of explicit arguments. Use `call_mode="named"` for keyword binding, `"positional"` for a sequence or `"single"` when the object itself is the argument. Omitted function defaults stay omitted. For paths, supply `features={"price": ["lines", 0, "price"]}`. Use string keys and zero-based integer indices, row then column for a NumPy matrix and column name then row for a pandas cell. Supply `adapter={"get": getter, "set": setter}` for custom records. The getter accepts the object and path. The setter also takes a replacement value and returns a rebuilt copy.

- `fixed` lists identifiers to keep constant. Unselected and fixed fields always come from `x`. Missing and opaque inputs are held fixed. `groups={"pair": ["a", "b"]}` defines an atomic player. Use disjoint groups. Change the members together and use complete records for grouped profile states.
- Choose one `reference` or a sequence of calls in `background`. A pandas background table represents one scalar keyword call per row. Optional `weights` must be finite and nonnegative with positive sum. Duplicate mass is preserved. Hybrids use the current call on a coalition and a single comparison record elsewhere. This can break dependencies. `constraint(case)` must return a Boolean for the reconstructed call. An illegal hybrid blocks attribution.
- `domain` maps identifiers to specifications. Types include `continuous`, `integer`, `boolean`, `nominal`, `ordinal`, `discrete_numeric` and `fixed`. Use inclusive `min` and `max`, `values` for a discrete numeric set, `levels` for labels, `ordered` for ordered categories, `step` for increments and `scale` for distance. You can also mark individual features with `fixed` or `group`. Dates, datetimes and durations need a step and explicit `units` such as `"days"` for dates. Keep time zones consistent. Supply legal levels for local exploration of strings. Boolean and Enum types already declare alternatives.

## Control evaluation

`target` selects a single name or list of names on a record, a class label on a nominal response, or a deterministic function of a raw output. All selected numeric fields and Boolean indicators share the same evaluations. Negative outputs are valid. Changing output structure, non-finite numbers and evaluation errors have separate diagnostics.

`budget=1024` counts actual cases including both original evaluations, failures and batch rows. `repeat_check=True` uses absolute numeric `tolerance=0` by default. `cache=True` enables reuse of eligible calls within this run. `batch` is an explicit callable that receives a list of complete cases and returns one raw result per case in order. It replaces scalar calls, including the repeat check. Optional `time_limit` is in seconds between calls.

`seed=0` initializes local sampling. For reproducible replay, give `design={"permutations": [["a", "b"], ["b", "a"]]}` or `design={"train": train, "holdout": test}` with separate lists of full calls. Explicit orders may be dependent, so standard errors are unavailable. For random permutations, check the number of completed paths. Additivity alone cannot establish sampling accuracy.

## Interpret the local model

Sampling varies numeric inputs within one scale of the center subject to support. The default scale comes from variation in observed calls, declared bounds or a heuristic 10% of the absolute input, with at least one unit for nonzero integers. Supply scale at zero. Finite states are sampled as alternatives. Constraints restrict the fitted region. Inspect attempts, rejections and the actual design.

Numeric differences are divided by scale. Category changes count as one mismatch. The maximum within each group is combined by root mean square across players. A distance `d` receives weight `exp(-(d/width)**2)`. Ridge minimizes weighted mean squared error plus the penalty on squared slopes. Zero penalty requires full rank. R² below 0.8 triggers a diagnostic. Constant validation outputs have no defined R². An indicator fit can leave the unit interval.

## Inspect the result

Check `status` and `diagnostics` first. `OK` denotes a complete run, `PARTIAL` limited usable output and `ERROR` a failed analysis. An inapplicable quantity may carry `NOT_APPLICABLE`. The object includes `values`, `targets`, `input_schema`, `output_schema`, `reference`, `methods`, `design`, `evaluation_stats`, `assumptions`, `limits` and `metadata`.

```python
from blackboxpeeker import peek, as_table

result = peek(lambda a: a*a, {"a": 3.0}, {"a": 2.0})
print(result.summary())
assert as_table(result, "attributions")[0]["value"] == 5
record = result.to_dict()
```

`as_table(result, table="attributions")` returns a list of records. Use the table names in the first section. `result.plot(table="attributions", target=None)` returns Matplotlib axes for one output. Use `"profiles"` for a numeric or categorical response. `to_dict()` returns JSON-compatible data for supported types. Custom objects and non-finite values can prevent export. Data may include actual inputs. Review the record before sharing it.

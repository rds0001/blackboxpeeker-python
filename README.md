# blackboxpeeker

[![Python package checks](https://github.com/rds0001/blackboxpeeker-python/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/rds0001/blackboxpeeker-python/actions/workflows/check.yml)

**Why did today's quote go up by 30?** Give `peek` the pricing function and two calls. It can attribute 20 to the larger order and 10 to faster delivery. With only one call, it can instead explore how the price behaves nearby.

blackboxpeeker is a type-aware, model-agnostic function explainer for reproducible calculations, business rules and prediction functions. It inspects arguments, builds valid comparisons and reports what it evaluated. No training data, fitted model or manual dummy coding is required.

| Question | Function | What to read |
| --- | --- | --- |
| What can vary? | `inspect_inputs` | Types, paths, levels and where the information came from |
| What explains a difference? | `peek`, `shapley` | Signed Shapley values relative to a reference or weighted background |
| What approximates the function nearby? | `local_surrogate` | LIME-style linear coefficients, coverage and held-out accuracy |
| Which of my scenarios meets a goal? | `what_if` | Actual outputs, changes and predicate matches |
| Where does the response change? | `profile`, `sensitivity` | Tested values, observed jump brackets, slopes, elasticity or category contrasts |
| Does changing two inputs together matter? | `interactions` | Four-call finite contrast at specified alternatives |
| Which inputs contributed most across my cases? | `importance` | Weighted mean absolute Shapley values per output |

## Install the Python package

With Python 3.10 or later, run `python -m pip install blackboxpeeker`. The core package requires only NumPy. For pandas tables and Matplotlib charts, run `python -m pip install "blackboxpeeker[tables,plot]"`.

For development, run `python -m pip install -e ".[tables,plot]"` from the repository root. The test matrix covers Python 3.10 and 3.14 on Linux, Windows and macOS.

## Explain a change

```python
from blackboxpeeker import peek, as_table

def cost(qty, delivery):
    return 100 + 2 * qty + (10 if delivery == "express" else 0)

x = {"qty": 20, "delivery": "express"}
ref = {"qty": 10, "delivery": "standard"}
r = peek(cost, x=x, reference=ref)
print(r)
print(as_table(r))
```

The baseline is **120**, the quote is **150**, and the contributions sum to the full difference. Quantity adds `2 × (20 − 10) = 20`. Express delivery adds 10. The residual is zero. The two delivery labels come from the supplied calls.

## Start with one call

Without a reference, `peek` fits a local surrogate if it can find enough distinct inputs.

```python
local = peek(lambda x: x*x, x={"x": 3.0})
print(local.values, local.methods["lime"])
```

The square is 9 at 3. Here the local scale is a heuristic 10% of the input magnitude. Check the holdout error before using the fitted slope. At zero, give a scale or bounds. A single category label supplies no alternatives.

## Compare with several calls

Use complete calls from a relevant comparison set. The following three orders have equal weight.

```python
background = [
    {"qty": 5, "delivery": "standard"},
    {"qty": 15, "delivery": "express"},
    {"qty": 10, "delivery": "standard"},
]
empirical = peek(cost, x, background=background)
print(empirical)
```

The baseline is 370/3. Quantity contributes 20 and delivery contributes 20/3. Supply `weights` to change the empirical distribution. A coalition takes all its missing fields from the same background row. Inserting the other fields from the current call can break dependencies.

## Make the domain explicit

Fit a local model within allowed quantities and labels. Then examine a rule that limits express orders to ten units.

```python
space = {"qty": {"type": "integer", "min": 1, "max": 50},
         "delivery": {"type": "nominal", "levels": ["standard", "express"]}}
fit = peek(cost, x, domain=space, method="lime", seed=7)
print(fit.methods["lime"])

def allowed(z):
    return z["delivery"] != "express" or z["qty"] <= 10

small = {"qty": 10, "delivery": "express"}
large = {"qty": 20, "delivery": "standard"}
blocked = peek(cost, small, large, constraint=allowed)
print(blocked.diagnostics)
grouped = peek(cost, small, large, constraint=allowed,
               groups={"order": ["qty", "delivery"]})
print(as_table(grouped))
```

The separate swaps would include a forbidden order of 20 express units. The first explanation reports `ERR_INVALID_COALITION`. Moving both fields together yields a single contribution of −10 for the order. The group changes the question and prevents attributing separate amounts to its members.

## How to read an explanation

- **Attribution.** Automatic Shapley mode enumerates up to eight features or disjoint groups when the budget permits. Larger games use complete random permutations. A sampled result can have a zero additivity residual. Only independent random paths support the reported standard errors. The comparison is marginal, with no conditional distribution inferred.
- **Local fit.** Numeric inputs are centered and scaled. Categorical and ordered alternatives use contrasts against the current level. Distance weights favor nearby calls. Check rank, effective sample size, holdout RMSE and R². A small finite domain can leave no independent validation cases. A coefficient describes the local fit, while a Shapley value allocates a baseline difference.
- **Direct tests.** A profile holds other fields fixed. A jump bracket covers two tested neighbors. A pair contrast describes just the chosen changes. A goal filters supplied candidates. These results cannot establish causation, find an unrestricted optimum or guarantee behavior outside the tested cases.

## Inputs, outputs and safeguards

Use keyword arguments in a dictionary, a positional sequence, or one structured argument with `call_mode="single"`. Select nested fields, NumPy cells and pandas cells with zero-based paths or supply a custom adapter. Inputs can be floating point, integer, Boolean, nominal, ordered, discrete numeric, temporal with declared steps and units, or fixed. Unselected fields keep their values from `x`.

Use `target` for a field, several named outputs, a class label or an output selector. Each call supplies all selected fields together. Boolean and class indicators take values zero and one. They carry no probability interpretation.

Use trusted functions and callbacks that can run repeatedly without mutating inputs or external state. Code runs in your session. Two original evaluations check repeatability by default. This check can miss hidden state. The default budget of 1,024 cases includes checks, failures and explicit batch rows. Eligible calls are cached within a run. A time limit is checked between calls.

Inspect `status`, `diagnostics`, `assumptions` and `evaluation_stats` before reading a table. `PARTIAL` means some evidence is usable with limitations. `ERROR` means the requested explanation failed. Share explicit permutation orders or separate training and holdout calls for replay. A seed alone cannot synchronize R and Python.

## Examples and help

Run `python examples/guide.py` from the source distribution with the optional extras. It covers portfolio inputs, adapters, multiple targets, direct analyses, plotting, failed calls and design replay. See `docs/api.md` for the option reference or use `help(peek)`. Call `r.plot()` explicitly for an attribution chart. Plot data are available through `as_table` without Matplotlib.

## Methods and citation

The native implementations draw on [Lundberg and Lee (2017)](https://arxiv.org/abs/1705.07874) for Shapley explanations and [Ribeiro, Singh and Guestrin (2016)](https://arxiv.org/abs/1602.04938) for local surrogates. They use neither the SHAP nor LIME software packages.

Cite RiskDataScience GmbH (2026), *blackboxpeeker 0.1.0 for Python*. Apache License 2.0. Maintained by Dr. Dimitrios Geromichalos. Report issues to <riskdatascience@web.de> with a small synthetic example and the package version.

[Examples](https://github.com/rds0001/blackboxpeeker-python/blob/main/examples/guide.py) · [API reference](https://github.com/rds0001/blackboxpeeker-python/blob/main/docs/api.md) · [Issues](https://github.com/rds0001/blackboxpeeker-python/issues) · [License](https://github.com/rds0001/blackboxpeeker-python/blob/main/LICENSE) · [R package](https://github.com/rds0001/blackboxpeeker-r)

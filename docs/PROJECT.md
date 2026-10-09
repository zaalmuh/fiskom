# Fiskom: Project Documentation

> Status (2026-10-09, third pass): the first-pass plan (bug fixes, float64, `(root, error)` returns,
> validation, pytest suite, plot API) and the second-pass plan (section 5, Tasks 0–5: Newton–Cotes,
> Romberg/Gauss–Legendre, ODE solvers, polynomial interpolation, fixed-point iteration) are implemented and
> were independently verified (`docs/TEST_REPORT.md`: PASS with minor issues). A bug-fix pass then resolved
> every open issue from that report (I-1 to I-6, N-1 to N-9 except N-5, which needed no change) and closed the
> listed test gaps (section 3). A follow-up pass fixed TEST_REPORT finding F-1 (fixedpoint `abs_epsilon`, 2.7)
> and documented F-3 as a limitation (3.3). `D:\fiskom\.venv\Scripts\python.exe -m pytest -q` reports
> **428 passed**.
> This document describes the code **as it is now**.
>
> `Daftar_Isi.pdf` is the contents section (pp. v–xi) of Chapra's *Applied Numerical Methods with MATLAB*:
> 24 chapters in six parts (modeling and error, roots and optimization, linear systems, curve fitting,
> integration and differentiation, ODEs). Chapter/section numbers below ("Ch 19.3") refer to that PDF.

---

## 1. Overview

### 1.1 Purpose

"Fiskom" (*fisika komputasi*, computational physics) is a small teaching library of numerical methods for
students, with an object-oriented API and quick Matplotlib plots. Four packages are implemented:

| Package | Classes | PDF chapters |
|---|---|---|
| `roots` | `bisection`, `falseposition`, `newtraph`, `secant`, `modifiedsecant`, `brent`, `fixedpoint` | Ch 5.4–5.5, 6.1–6.4 |
| `integral` | `trapezoid`, `simpson13`, `simpson38`, `romberg`, `gaussquad` | Ch 19.3–19.5, 20.2–20.3 |
| `ode` | `euler`, `heun`, `rk4` | Ch 22.2–22.5 |
| `interpolate` | `newtint`, `lagrange` | Ch 17.2–17.3 |

`roots/new.py` is an empty file. Every method is a class with the same pattern:

```python
solver = SomeMethod(<function or data>, <parameters>)   # validates inputs, raises early
result, error = solver.calculate()   # always a 2-tuple; meaning of result/error depends on the class
solver.iterations, solver.converged  # only on iterative classes (all roots classes and romberg)
fig, ax = solver.plot(ax=None, show=True)   # reuses the cached result unless an input changed
```

### 1.2 Tech stack

| Item | Value |
|---|---|
| Language | Python, `requires-python = ">=3.9"`; `.python-version` is `3.12` |
| Interpreter used | project venv `D:\fiskom\.venv` (Python 3.12.7, created with `py -3.12`) |
| Packages in the venv | numpy 2.5.3, matplotlib 3.11.2, scipy 1.18.1, pytest 9.1.1 |
| Package / env manager | [uv](https://docs.astral.sh/uv/) is declared (`pyproject.toml` + `uv.lock`) but **not installed** on the development machine |
| Runtime deps (`pyproject.toml`) | `numpy>=2.0.2`, `matplotlib>=3.9.4`, `scipy>=1.13.1` (used only by the tests as a reference oracle, `brentq`), `jupyter>=1.1.1` (only for the notebook) |
| Dev deps | `[dependency-groups] dev = ["pytest>=8.3"]`. **`uv.lock` was not regenerated** and has no pytest entry |
| pytest config | `[tool.pytest.ini_options] testpaths = ["tests"]`, `pythonpath = ["."]` |
| Project name | `kode-fisika-komputasi` v0.1.0 (the README calls it "Fiskom"). No `[build-system]`, so it is not pip-installable |

### 1.3 Install and run

With uv (not verified, because uv is not installed here):

```bash
uv sync
uv run python -m pytest -q
uv run python examples/false_position_demo.py
uv run jupyter notebook notebook.ipynb
```

Without uv (the situation on the development machine): `python` on `PATH` is the Microsoft Store alias, so use
the project venv directly.

```bash
# one-time setup, from D:\fiskom
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install numpy matplotlib scipy pytest

# test suite (headless, Agg backend via tests/conftest.py); 428 tests
D:\fiskom\.venv\Scripts\python.exe -m pytest -q
```

The suite also passes with `-W error` (every warning turned into an error) and from another working directory
(`pytest -q D:/fiskom`).

### 1.4 Directory layout

```
fiskom/
├── pyproject.toml            # metadata, deps, dev group (pytest), pytest config
├── uv.lock                   # locked deps (stale: no pytest)
├── .python-version           # "3.12"
├── .venv/                    # project virtual environment (Python 3.12.7), not in git
├── .gitignore
├── README.md                 # Indonesian intro, feature list, usage example, how to run tests
├── bisection.png             # image used by README
├── Daftar_Isi.pdf            # table of contents of the reference textbook (roadmap for new methods)
├── main.py                   # uv "hello" stub, unrelated to the library
├── notebook.ipynb            # 4 markdown + 4 code cells: bisection, false position, Newton-Raphson demos
├── roots/                    # root finding
│   ├── __init__.py           # re-exports the 7 classes
│   ├── bracketmethod.py      # bisection, falseposition
│   ├── openmethod.py         # newtraph, secant, modifiedsecant, brent, fixedpoint
│   ├── utils.py              # validation, errors, warnings, result cache, evaluation and plotting helpers
│   └── new.py                # empty
├── integral/                 # numerical integration
│   ├── __init__.py           # re-exports the 5 classes
│   ├── newtoncotes.py        # trapezoid, simpson13, simpson38 (shared base class _newtoncotes)
│   ├── quadrature.py         # romberg, gaussquad
│   └── utils.py              # validate_integral, function_values, plot_integral
├── ode/                      # initial-value ODE solvers
│   ├── __init__.py           # re-exports euler, heun, rk4
│   ├── initialvalue.py       # euler, heun, rk4 (shared base class _initialvalue)
│   └── utils.py              # validate_ivp, time_grid, integrate
├── interpolate/              # polynomial interpolation
│   ├── __init__.py           # re-exports newtint, lagrange
│   ├── polynomial.py         # newtint, lagrange
│   └── utils.py              # validate_data, validate_query, to_output, plot_interpolation
├── examples/
│   └── false_position_demo.py  # falseposition demo + plot; runs from any cwd (sys.path fix)
├── tests/
│   ├── conftest.py           # forces Agg backend, monkeypatches plt.show, closes figures
│   ├── cases.py              # shared test functions (cubic, cos, sqrt2, exp) with true roots
│   ├── test_bracket_methods.py   # 98 tests
│   ├── test_open_methods.py      # 85 tests (incl. fixedpoint)
│   ├── test_plotting.py          # 53 tests (roots plots)
│   ├── test_integral.py          # 80 tests
│   ├── test_ode.py               # 63 tests
│   └── test_interpolate.py       # 49 tests
├── docs/
│   ├── PROJECT.md            # this file
│   └── TEST_REPORT.md        # independent tester's report
└── .claude/agents/           # documenter / implementer / tester agent definitions
```

---

## 2. Features

### 2.0 Behavior shared by all classes

- **Validation in `__init__`**. Root finders use `roots/utils.py:8` `validate_common`: `func` must be
  callable (`TypeError`), `epsilon` must be a finite number > 0 (`ValueError`), `max_iterations` must be an
  `int` >= 1 with `bool` rejected (`ValueError`). Numeric inputs are stored as Python `float` (float64).
  `integral`, `ode` and `interpolate` have their own validators (sections 2.8–2.10).
- **Bracket check** (`roots/utils.py:30` `check_bracket`, used by bisection, false position, Brent at the
  start of `calculate()`): non-finite `a`/`b` (inf or NaN) raise `ValueError`, `a == b` raises `ValueError`,
  non-finite `f(a)`/`f(b)` raises `ValueError`, and same-sign endpoints raise `ValueError`. If `f(a) == 0`
  (or `f(b) == 0`) the method returns `(endpoint, 0.0)` with `converged=True` and `iterations=0`. Interval
  order does not matter.
- **Non-finite f inside a bracket**: bisection, false position and Brent raise `ArithmeticError` as soon as
  f(x) at a new point is inf or NaN (`roots/utils.py:92` `check_function_value`), instead of iterating on
  meaningless signs.
- **Return contract:** `calculate()` always returns a 2-tuple and caches it in `self._result`. Root finders
  return two Python `float`s. The meaning of `error` depends on the method (see each one, and the README).
- **Convergence is tested after every new estimate**, so a run that reaches the tolerance on the last allowed
  iteration reports `converged=True` with no warning (all root finders and Romberg).
- **Non-convergence:** when `max_iterations` is reached, `warnings.warn(..., RuntimeWarning)` with the
  message `"Iterasi maksimum N tercapai, akar mungkin tidak ditemukan."` (`roots/utils.py:98`). The method
  still returns its last estimate, with `converged=False`.
- **Divergence** in open methods: a non-finite iterate raises `ArithmeticError` (`roots/utils.py:86`).
  A zero denominator raises `ZeroDivisionError`.
- **Relative error** (`roots/utils.py:56` `relative_error`, used by Newton-Raphson, secant, modified secant
  and Romberg): `|x_new - x_old| / |x_new|`, or the absolute difference when `x_new == 0`. These methods can
  step exactly onto a root at 0. Fixed-point iteration also reports this relative step, but it converges only
  linearly and never lands exactly on 0, so it has a second, absolute test on the step with its own tiny
  tolerance `abs_epsilon` (default 1e-15, section 2.7).
- **Result cache and plotting:** `plot(ax=None, show=True) -> (fig, ax)` for every class. `calculate()` stores
  a snapshot of the class's inputs (the names in the class attribute `_inputs`, for example
  `('func', 'a', 'b', 'epsilon', 'max_iterations')`). `plot()` reuses the cached result, and calls
  `calculate()` again only if it never ran or if any input was changed afterwards (`roots/utils.py:131`
  `start_calculation`, `:140` `cached_result`; arrays are compared by content, functions by identity).
  Root-finder plots sample 100 points over a method-specific range, widened so the root is visible
  (`roots/utils.py:150` `plot_range`). Functions are evaluated vectorized, falling back to a per-element loop
  for scalar-only functions such as `math.cos` (`roots/utils.py:105` `evaluate`). `plot_result`
  (`roots/utils.py:160`) draws f(x), a y=0 line and a red root marker, sets the y-limits to include 0, widens a
  zero y-range to [-1, 1], and calls `plt.show()` only if `show=True`. Pass `ax=` to draw on existing axes.
- Imports: `from roots import bisection, ...`, `from integral import trapezoid, ...`, `from ode import rk4`,
  `from interpolate import newtint`, or the module paths (`from roots.bracketmethod import bisection`).

Root-finder example values below are for f(x) = x^3 - 2x - 5 (root 2.0945514815423265), measured on the
current code.

### 2.1 `bisection` (`roots/bracketmethod.py:7`), PDF Ch 5.4

```python
bisection(func, a, b, epsilon=0.001, max_iterations=1000)
.calculate() -> (root, error)        # error = residual |f(root)|
.plot(ax=None, show=True) -> (fig, ax)   # range [a, b]
```

- Iteration: m = (a+b)/2, keep the half with the sign change.
- Stops when `|f(m)| < epsilon` (residual test only, no interval-width test). At the iteration limit it
  returns the midpoint of the final bracket and warns.
- `bisection(f, 2, 4, 1e-5).calculate()` gives `(2.0945510864257812, 4.410067734994527e-06)` after 18 iterations.

### 2.2 `falseposition` (`roots/bracketmethod.py:91`), PDF Ch 5.5

```python
falseposition(func, a, b, epsilon=0.001, max_iterations=1000)
.calculate() -> (root, error)        # error = residual |f(root)|
```

- Iteration: c = b - f(b)(a-b)/(f(a)-f(b)), keep the sub-interval with the sign change. Plain regula falsi
  (no Illinois modification), so it can be slow when one endpoint stagnates.
- Stops when `|f(c)| < epsilon`. At the limit it returns the **last `c`** and warns.
- `falseposition(f, 2, 4, 1e-5)` gives `(2.09455079193847, 7.70e-06)` after 22 iterations.

### 2.3 `newtraph` (Newton-Raphson) (`roots/openmethod.py:7`), PDF Ch 6.2

```python
newtraph(f, x_0, dfunc, epsilon=0.001, max_iterations=1000)   # derivative is the 3rd argument
.calculate() -> (root, error)        # error = relative step
.plot(...)                           # range [x_0 - 1, x_0 + 1], widened to the root
```

- `dfunc` must be callable (`TypeError`). x_new = x - f(x)/f'(x). If f(x) == 0 exactly, it returns
  `(x, 0.0)`. If f'(x) == 0 it raises `ZeroDivisionError`. Runs exactly `max_iterations` steps at most.
- Stops when the relative step is below `epsilon`.
- `newtraph(f, 3, df, 1e-5)` gives `(2.0945514815423474, 9.18e-08)` after 5 iterations.

### 2.4 `secant` (`roots/openmethod.py:91`), PDF Ch 6.3

```python
secant(f, x_0, x_1, epsilon=0.001, max_iterations=1000)
.calculate() -> (root, error)        # error = relative difference of the last two iterates
.plot(...)                           # range [min(x_0,x_1) - 1, max(x_0,x_1) + 1]
```

- `x_0 == x_1` raises `ValueError` in `__init__`. f(x_0) == f(x_1) raises `ZeroDivisionError`.
- The starting pair is tested once before the loop (if it already meets the tolerance, `iterations=0`). After
  that, the tolerance is tested right after each new iterate, including the last allowed one.
- `secant(f, 2, 3, 1e-5)` gives `(2.094551481227599, 9.79e-07)` after 5 iterations.

### 2.5 `modifiedsecant` (`roots/openmethod.py:186`), PDF Ch 6.3

```python
modifiedsecant(f, x_0, delta=0.001, epsilon=0.001, max_iterations=1000)
.calculate() -> (root, error)        # error = relative step
.plot(...)                           # range [x_0 - 1, x_0 + 1]
```

- x_new = x - f(x)·delta / (f(x+delta) - f(x)). `delta` is an **absolute** perturbation (the textbook uses a
  relative δ·x). `delta == 0` raises `ValueError`. f(x+delta) == f(x) raises `ZeroDivisionError`.
- Returns the newest iterate `x_new`, with error `relative_error(x_new, x_previous)`.
- `modifiedsecant(f, 4)` gives `(2.094551697309159, 1.41e-04)` after 5 iterations.

### 2.6 `brent` (Brent–Dekker) (`roots/openmethod.py:274`), PDF Ch 6.4

```python
brent(f, a, b, epsilon=1e-6, abs_epsilon=1e-6, max_iterations=1000)
.calculate() -> (root, error)        # error = half width of the final bracket
.plot(...)                           # range [min(a,b) - 1, max(a,b) + 1]
```

- Combines bisection, linear interpolation and inverse quadratic interpolation. Tolerance
  δ = (abs_epsilon + epsilon·|b|)/2. Stops when f(b) == 0 or |c - b|/2 < δ, where c is the contrapoint
  (f(b) and f(c) have opposite signs). The test runs after every new estimate, including the last allowed one.
- **error = |c − b|/2**, the half width of the final bracket, so the true root lies in
  [root − 2·error, root + 2·error]. It is **0.0 when f(root) is exactly 0** (including an endpoint root).
  The same definition holds when the iteration limit is reached.
- `abs_epsilon` must be a finite number > 0 (`ValueError`, also for non-numeric values such as `"a"`).
- `brent(f, 2, 4)` gives `(2.0945513696996656, 7.74e-07)` after 5 iterations. With `epsilon=abs_epsilon=1e-12`
  it needs 6 iterations (plain bisection would need about 41). The tester found agreement with
  `scipy.optimize.brentq` to <= 4e-14 at tol 1e-12.

### 2.7 `fixedpoint` (`roots/openmethod.py:420`), PDF Ch 6.1

```python
fixedpoint(g, x_0, epsilon=0.001, max_iterations=1000, abs_epsilon=1e-15)   # solves x = g(x)
.calculate() -> (root, error)
.plot(...)                           # f(x) = g(x) - x on [x_0 - 1, x_0 + 1], widened to the root
```

- x_{i+1} = g(x_i). `x_0` must be a finite number (`ValueError` for strings, `None`, inf, NaN, lists).
  `abs_epsilon` must be a finite number > 0 (`ValueError` otherwise, as in Brent). It is the last parameter,
  so positional calls with `max_iterations` still work.
- **Stopping rule**, tested after each new iterate: converged when the relative step
  |x_new − x_old| / |x_new| < epsilon (the absolute step if x_new == 0), **or** when the absolute step
  |x_new − x_old| < abs_epsilon. **error** is the relative step, except when the iteration stopped on the
  absolute test; then error is the absolute step |x_new − x_old|.
- The absolute test only matters near 0. It lets a root at exactly 0 converge (linear convergence keeps the
  relative step constant there): `fixedpoint(lambda x: x/2, 1, 1e-8)` gives `(8.88e-16, 8.88e-16)` in 50
  iterations. Because `abs_epsilon` is tiny and separate from `epsilon`, small nonzero roots keep relative
  accuracy: `fixedpoint(lambda x: (x + 1e-10)/2, 1e-9)` gives `(1.0005493e-10, 5.49e-04)` after 14 iterations,
  stopping on the relative test. Relative accuracy holds for roots larger than about `abs_epsilon / epsilon`
  (1e-12 with the defaults); pass a larger `abs_epsilon` to stop sooner near 0, or a smaller one for tinier roots.
- The error is step-based, so with slow linear convergence it understates the true distance to the root
  (for g(x) = 0.99x each step is about 1% of |x − 0|). Slow convergence to a root at 0 can also need many
  iterations to get the step below `abs_epsilon` (about 2,980 for 0.99x from 1, above the default limit of 1000).
- A non-finite iterate raises `ArithmeticError`. `g` is evaluated under `np.errstate`, so a NumPy overflow
  (for example `fixedpoint(np.exp, 10)`) raises `ArithmeticError` with no `RuntimeWarning`, also under
  `-W error`. Python float overflow inside `g` (`x**2`) raises Python's `OverflowError`, a subclass of
  `ArithmeticError`.
- `fixedpoint(lambda x: np.exp(-x), 0, 1e-8)` gives `(0.5671432919855762, 7.68e-09)` after 35 iterations.

### 2.8 Integration (`integral/`)

```python
trapezoid(func, a, b, n=100)    simpson13(func, a, b, n=100)    simpson38(func, a, b, n=99)
romberg(func, a, b, epsilon=1e-8, max_iterations=20)
gaussquad(func, a, b, n=3)
.calculate() -> (integral, error)    # Python floats
```

- Validation (`integral/utils.py:9` `validate_integral`): callable `func` (`TypeError`); finite `a`, `b` with
  `a != b`; integer `n` (not `bool`) >= the rule's minimum and a multiple of 2 (Simpson 1/3) or 3 (Simpson 3/8)
  (`ValueError`). `a > b` gives the negated integral (all five classes).
- Function values come from `integral/utils.py:37` `function_values`, evaluated under `np.errstate`. Any
  inf/NaN raises `ArithmeticError`, with no NumPy `RuntimeWarning` first (also under `-W error`).
- Newton–Cotes error = Richardson estimate `2^p/(2^p − 1)·|I_2n − I_n|` (p = 2 trapezoid, p = 4 Simpson).
- `romberg` (`integral/quadrature.py:19`): table from trapezoid estimates with 1, 2, 4, … segments.
  error = `relative_error(best_new, best_old)`. **Convergence is tested only from the 2nd added row on**
  (`iterations >= 2`), so a coincidence T(1) = T(2) cannot stop it early: `romberg(lambda x:
  x*(1-x)*(x-0.5)**2, 0, 1)` gives 1/120 in 3 iterations. With `max_iterations=1` it therefore always warns.
  **`max_iterations` is capped at 25** (`ROMBERG_MAX_ITERATIONS`, `ValueError` above it), because row k
  evaluates 2^(k−1) new points. Sets `iterations`, `converged` and `table`.
- `gaussquad` (`integral/quadrature.py:125`): n-point Gauss–Legendre (n = 1…100), error = |G_{n+1} − G_n|.
- `plot()` (`integral/utils.py:50` `plot_integral`): f on [a, b] (200 samples), shaded area, y=0 line, red
  nodes (n + 1 equally spaced nodes; Romberg: the 2^k + 1 nodes of the finest level; Gauss: the Gauss points),
  plus straight segments for the trapezoid rule.

### 2.9 ODE initial-value solvers (`ode/`)

```python
euler(dydt, (t0, tf), y0, h)    heun(...)    rk4(...)
.calculate() -> (y, error)       # time grid in solver.t
```

- `dydt(t, y)` receives `y` as a float64 1-D array (length 1 for a scalar ODE), so write `np.sin(y)` or
  `y[0]`, not `math.sin(y)`. It receives a **copy** of the state, so in-place changes to `y` cannot corrupt
  the stored solution.
- Grid: n = ceil((tf − t0)/h) steps with a 1e-12 tolerance (so (0, 2.1) with h = 0.3 gives 8 points, not 9);
  the last step is shortened to end exactly at tf.
- `y` has shape (n+1,) for a scalar y0 or (n+1, m) for a system. error = Richardson step-doubling estimate at
  tf, `2^p/(2^p − 1)·max|y_h(tf) − y_{h/2}(tf)|` (p = 1, 2, 4). A non-finite state raises `ArithmeticError`.
- Validation (`ode/utils.py:14` `validate_ivp`): `TypeError` for a non-callable `dydt`; `ValueError` for a bad
  tspan, h, y0 or a wrong-length `dydt` result.

### 2.10 Polynomial interpolation (`interpolate/`)

```python
newtint(x, y, xq)    lagrange(x, y, xq)
.calculate() -> (value, error)   # float for scalar xq, array of xq's shape otherwise
```

- error = |p_{n−1}(xq) − p_{n−2}(xq)| (the last Newton term). `newtint.coefficients` holds the divided
  differences and is recomputed by `calculate()`.
- Validation (`interpolate/utils.py`): 1-D finite data of equal length >= 2 with distinct x; `xq` must be
  finite and **non-empty** (`ValueError`).
- `plot()`: data points, the polynomial on [min(x, xq), max(x, xq)] (200 samples), and the query points.

### 2.11 Helpers in `roots/utils.py`

| Function | Purpose |
|---|---|
| `validate_common(func, epsilon, max_iterations)` (line 8) | shared input validation |
| `check_bracket(func, a, b)` (line 30) | bracket validation, returns an endpoint root or `None` |
| `relative_error(x_new, x_old)` (line 56) | relative step with an absolute fallback at exactly 0 |
| `validate_number(value, name)` (line 67) | finite real number or `ValueError` (fixedpoint `x_0`) |
| `check_finite(x, method)` (line 86) | raises `ArithmeticError` on an inf/NaN iterate |
| `check_function_value(fx, x, method)` (line 92) | raises `ArithmeticError` on inf/NaN f inside a bracket |
| `warn_max_iterations(max_iterations)` (line 98) | emits the `RuntimeWarning` |
| `evaluate(func, x)` (line 105) | vectorized evaluation with a scalar fallback |
| `input_key`, `start_calculation`, `cached_result` (lines 126–140) | result cache that notices changed inputs |
| `plot_range(lo, hi, root)` (line 150) | widens the range to include the root (10% margin) |
| `plot_result(x, y, result, func, ax=None, show=True)` (line 160) | draws the plot and returns `(fig, ax)` |

### 2.12 Tests, demos, docs

- **pytest suite** (`tests/`, 428 tests): accuracy against textbook and analytic values (Brent also against
  `scipy.optimize.brentq`), exact `error` definitions for every class, convergence on the last allowed
  iteration, exact iteration counts at the limit, Brent's interpolation (iteration bound) and bracket-width
  error, NaN inside a bracket, infinite endpoints, input validation, root at 0 and a small nonzero root
  (fixedpoint, including `abs_epsilon`), divergence/overflow under `-W error`, Romberg first-row false
  convergence and the `max_iterations` cap, reversed limits for every integration class, the ODE grid tolerance
  and in-place `dydt`, empty `xq`, and plotting (returns, root marker, y=0 line, zero y-range guard, `show`
  flag, cache reuse, trapezoid segments, Romberg/Gauss nodes, interpolation sample count). Recomputation after
  an input change is tested directly for 13 classes, by changing one input attribute each; simpson13,
  simpson38, heun and rk4 are covered only through their shared base classes. Dropping some other input from
  a class's `_inputs` would not be caught.
- `examples/false_position_demo.py`: runs `falseposition(f, 1, 4, 0.0001)` and plots.
- `notebook.ipynb`: explanations and demos of bisection, false position and Newton-Raphson.
- `README.md`: feature list with one usage line per class; the usage example runs and its printed output
  matches the real output exactly.

---

## 3. Current limitations / issues

### 3.1 Bugs from `docs/TEST_REPORT.md`: all resolved

| # | Problem | Status |
|---|---|---|
| I-1 | secant and brent did not test the result of the last allowed iteration | **Resolved.** Both test after each new estimate (2.4, 2.6). |
| I-2 | NaN f(x) inside the bracket went unchecked (false Brent convergence; bisection/false position ran all iterations) | **Resolved.** `ArithmeticError` for inf/NaN f inside the bracket (2.0). Inf values also raise. |
| I-3 | Brent's `error` was not always the half bracket width (exact hit returned |s_bis|, limit returned |s_cur|) | **Resolved.** error = |c − b|/2 everywhere, 0.0 on an exact zero (2.6). |
| I-4 | infinite bracket endpoints were accepted | **Resolved.** `ValueError` in `check_bracket`. |
| I-5 | non-numeric Brent `abs_epsilon` raised NumPy's `TypeError` | **Resolved.** `ValueError`, same as `epsilon`. |
| I-6 | `plot()` reused a stale result after inputs changed | **Resolved** for all 17 classes: input snapshot + recompute (2.0). |
| N-1 | Romberg could accept convergence after the first row | **Resolved.** Tested from iteration 2 on (2.8). |
| N-2 | fixedpoint could not converge to a root at 0 | **Resolved.** Separate absolute step test with `abs_epsilon` (default 1e-15) (2.7). The first fix (absolute step whenever |x_new| <= epsilon) accepted small nonzero roots after one step (TEST_REPORT F-1); replaced. |
| N-3 | ODE `dydt` changing `y` in place corrupted the solution | **Resolved.** `dydt` receives a copy (2.9). |
| N-4 | non-finite integrand warned first and gave a `RuntimeWarning` exception under `-W error` | **Resolved.** `np.errstate` in `function_values` (and around `g` in fixedpoint). |
| N-5 | `fixedpoint(lambda x: x**2, 10)` raises Python's `OverflowError` | No change needed (it is an `ArithmeticError`). |
| N-6 | README did not say `dydt` gets an array | **Resolved.** README note added. |
| N-7 | Romberg `max_iterations` was unbounded | **Resolved.** Capped at 25 (2.8). |
| N-8 | empty `xq` worked in `calculate()` but crashed in `plot()` | **Resolved.** Rejected by validation (`ValueError`). |
| N-9 | fixedpoint did not validate `x_0` | **Resolved.** Finite-number check (2.7). |

### 3.2 Test gaps from `docs/TEST_REPORT.md`: all closed

| Gap | New test(s) |
|---|---|
| `modifiedsecant` returning the previous iterate was not caught | `test_modifiedsecant_returns_exact_new_iterate_and_error` (exact equality with a replayed iteration) |
| Brent tests checked only accuracy | `test_brent_uses_interpolation` (<= 10 iterations at 1e-12; bisection needs ~41) |
| Brent `error` and `abs_epsilon` validation never asserted | `test_brent_error_brackets_true_root`, `test_brent_error_is_half_bracket_at_limit`, `test_brent_exact_hit_error_is_zero`, `test_brent_invalid_abs_epsilon` |
| Open-method `error` only checked as `< 1e-10` | `test_newtraph_error_definition`, `test_secant_error_definition`, the modifiedsecant test above |
| Iteration-limit tests used `<=` | `test_iteration_limit_counts_exactly` (bracket and open) |
| zero y-range guard, y=0 line, `show=False` for `roots`, cache reuse beyond bisection | `test_plot_result_zero_function_guard`, `test_plot_draws_zero_line`, `test_plot_show_flag`, `test_plot_reuses_cached_result_all` |
| gaussquad reversed limits | `test_gaussquad_reversed_limits` |
| ODE grid tolerance never exercised | `test_grid_tolerance_triggered` ((0, 2.1), h = 0.3 → 8 points) |
| plot details (trapezoid segments, y=0 line/shading, Romberg/Gauss nodes, fixedpoint range widening, 200 interpolation samples) | `test_trapezoid_plot_draws_segments`, `test_integral_plot_zero_line_and_shading`, `test_romberg_plot_marks_finest_level_nodes`, `test_gaussquad_plot_marks_gauss_points`, `test_fixedpoint_plot_widens_range`, `test_plot_polynomial_sample_count` |

### 3.3 Other limitations

- **Environment:** `uv` is missing and `uv.lock` has no pytest, so `uv sync` / `uv run pytest` have never been
  verified (`pyproject.toml`, `uv.lock`). Tests run with the project venv (1.3).
- **Scope:** PDF Ch 5–6 (roots, except polynomial roots), 17.2–17.3, 19.3–19.5, 20.2–20.3 and 22.2–22.5 are
  covered. No regression, splines, differentiation, linear-system, optimization, adaptive or boundary-value
  methods (see section 4). `roots/new.py` is empty.
- **Missing root methods from the PDF:** polynomial roots (Ch 6.6).
- **Algorithmic limits:** bisection and false position stop only on the residual |f| < epsilon. Steep functions
  can stop with a large x-error, and the result depends on the scaling of f. False position has no
  anti-stagnation fix. The `modifiedsecant` delta is absolute. Romberg needs at least 2 added rows to converge.
  gaussquad never evaluates the endpoints, so an endpoint singularity gives a finite but inaccurate value.
- **Validation consistency:** `fixedpoint` checks that `x_0` is finite, but `newtraph`, `secant` and
  `modifiedsecant` still only call `float()` on their starting points (inf is accepted).
- **Attributes reassigned after `__init__` are not re-validated (kept as a documented limitation).** All
  validation and normalization happen in `__init__`. The cache notices a changed attribute and `plot()` /
  `calculate()` recompute with it, but nothing checks the new value, so it can silently give a wrong answer:
  - `s = simpson13(lambda x: x**3, 0, 2, 4); s.calculate(); s.n = 3; s.plot()` silently gives 3.0947
    (true value 4), because the even-`n` check is skipped.
  - an ODE solver created with a scalar `y0`, then `s.y0 = np.array([1., 2.])`, silently returns only
    component 0 (the scalar/system choice is fixed in `__init__`). Assigning a plain float (`s.y0 = 2.0`,
    on any ODE solver) raises `AttributeError: 'float' object has no attribute 'size'` instead of a clear message.
  - `r.max_iterations = 40` on a `romberg` object bypasses the cap of 25.
  **Create a new object instead of reassigning attributes** when an input changes.
- **API consistency:** lowercase class names (PEP 8 expects CapWords). The first parameter is `func` in the
  bracket classes but `f` in the open ones. `newtraph(f, x_0, dfunc)` puts the derivative after the guess.
  The root finders have no shared base class, so `__init__`/`plot` code is duplicated 7 times.
- **Messages and docstrings are in Indonesian**, while these docs are in English. No type hints.
- **Packaging:** no `[build-system]`. The packages import only from the project root (or via pytest's
  `pythonpath`). `main.py` is an unused stub. `jupyter` is a runtime dependency although only the notebook
  needs it.
- **No CI, linter or coverage.**

---

## 4. Potential development

Topics from `Daftar_Isi.pdf` that are **not** in the section 5 plan (by PDF chapter), followed by
non-method ideas.

**Part One – Modeling and error analysis**
- Ch 4: roundoff/truncation demos (machine epsilon, Taylor-series truncation error, total-error vs step-size
  plot for finite differences). Good teaching notebooks rather than library code.
- Ch 1.4 / 3.6 case studies (bungee jumper with drag) as examples once the ODE solvers exist.

**Part Two – Roots and optimization**
- Ch 6.6: polynomial roots (Müller, Bairstow, or companion matrix via `numpy.roots` as a reference).
- Ch 7.2: 1D optimization (golden-section search, parabolic interpolation, Newton). These fit the existing
  `calculate()/plot()` pattern well.
- Ch 7.3: multidimensional optimization (Nelder–Mead, steepest descent).
- Ch 12.2: Newton-Raphson for systems of nonlinear equations.

**Part Three – Linear systems**
- Ch 9: naive Gauss elimination, partial pivoting, Thomas algorithm for tridiagonal systems (needed later for
  cubic splines and finite-difference BVPs). `error` = residual norm ‖Ax − b‖∞.
- Ch 10: LU and Cholesky factorization.
- Ch 11: matrix inverse and condition number.
- Ch 12.1: Jacobi / Gauss-Seidel with relaxation.
- Ch 13: power method (largest/smallest eigenvalue), inverse power method.

**Part Four – Curve fitting**
- Ch 14: linear least-squares regression (slope, intercept, r², standard error), linearization of
  exponential/power models.
- Ch 15: polynomial, multiple and general linear least squares, nonlinear regression.
- Ch 16: sinusoid fitting, DFT/FFT and the power spectrum.
- Ch 17.4–17.5: inverse interpolation, Runge-phenomenon demo.
- Ch 18: linear, quadratic and cubic splines (natural/clamped), 2D interpolation.

**Part Five – Integration and differentiation**
- Ch 19.6: trapezoid on unequally spaced data (`x`, `y` arrays).
- Ch 19.7–19.8: open Newton–Cotes formulas and double integrals.
- Ch 20.4: adaptive Simpson quadrature.
- Ch 21: finite-difference derivatives (forward/backward/centered, O(h²) and O(h⁴)), Richardson
  extrapolation, derivatives of unequally spaced data, partial derivatives / gradient fields.

**Part Six – ODEs**
- Ch 22.3: midpoint method (alongside Heun).
- Ch 23.1: adaptive RK (RK45 / Dormand–Prince) with step-size control.
- Ch 23.2–23.3: multistep methods, stiffness, implicit (backward) Euler.
- Ch 24: boundary-value problems by shooting (reuses the root finders and ODE solvers) and finite differences
  (reuses a tridiagonal solver).
- Physics extras not in the PDF: symplectic Verlet / leapfrog for mechanics, energy-drift plots.

**Non-method ideas**
- A shared base class (`Method` with validation, caching and plot plumbing) and PEP 8 aliases (`Bisection = bisection`).
- A result object (`root`, `error`, `iterations`, `converged`, `history`) and convergence-history plots
  (error vs iteration on a log scale), iteration tables, and a "compare all methods" helper.
- Packaging: `[build-system]`, a `fiskom` import name, `jupyter` moved to an optional group, `uv lock`.
- Quality: ruff, mypy, coverage, a GitHub Actions matrix (3.9–3.13). Docs site (MkDocs) with the theory of each method.
- A small CLI (low priority for a teaching library).

---

## 5. Implementation plan

> **Implementation status (2026-10-09): Tasks 0–5 DONE.** `D:\fiskom\.venv\Scripts\python.exe -m pytest -q`
> reports **288 passed** (116 existing + 172 new). Environment: project venv `D:\fiskom\.venv` created from
> Python 3.12.7 (`py -3.12`), with numpy 2.5.3, matplotlib 3.11.2, scipy 1.18.1, pytest 9.1.1. `.python-version`
> is now `3.12`. `pyproject.toml` and `uv.lock` are unchanged (`>=3.9` already allows 3.12; uv is unavailable,
> so the lock was not regenerated). The 116 existing tests passed on 3.12 without changes. Deviations:
> `tests/test_bracket_methods.py::test_package_reexports` pinned `roots.__all__` exactly, so `"fixedpoint"` was
> added to its expected set; the Task 2 grid check `t == [0, .3, .6, .9, 1.0]` is asserted with `atol=1e-15`,
> because `3 * 0.3` is `0.8999999999999999` in float64 (`t[-1] == 1.0` is exact).

> **Bug-fix pass (2026-10-09, after Tasks 0–5):** the issues that were deferred here (I-1 to I-6) and the
> tester's new findings N-1 to N-9 are fixed, and the test gaps are closed (section 3). The suite now has
> **420 tests** (428 after the later F-1 fix). The task descriptions below are kept as written for the record; where a later fix changed a
> detail (Romberg needs `iterations >= 2` and `max_iterations <= 25`, fixedpoint's error near 0, empty `xq`
> rejected), section 2 describes the current behavior.

Scope: one working session, new methods only, from `Daftar_Isi.pdf`. The open bugs and test gaps in 3.1–3.2
were **deferred** and were not part of this plan (none of them blocks new work). The only exception is the
lesson from I-1: new iterative loops must test convergence **after** computing each new estimate, so the last
allowed iteration can still converge.

Selection rationale: integration and interpolation are promised in the README, and `integral/` already
exists. ODE solvers are the core of a computational-physics course. Romberg/Gauss reuse the trapezoid
rule. Fixed-point iteration is the only basic root method from PDF Ch 6 that is still missing.

### Conventions every task must follow

These match the existing `roots` package.

1. **Class per method**, lowercase name like the existing classes. All inputs go to `__init__`, which
   validates and raises early. `calculate()` takes no arguments and returns a **2-tuple
   `(result, error)`**, caching it in `self._result`. `plot(ax=None, show=True)` returns `(fig, ax)`, calls
   `calculate()` only if `self._result is None`, and calls `plt.show()` only if `show`.
2. **Validation helpers** live in the package's own `utils.py`. Reuse `roots.utils.validate_common`
   (iterative methods), `relative_error`, `check_finite`, `warn_max_iterations` and `evaluate`
   (`from roots.utils import ...`). Error types: `TypeError` for a non-callable function, `ValueError` for bad
   numbers/shapes, `RuntimeWarning` at the iteration limit, `ArithmeticError` for non-finite values.
3. Scalar results are Python `float`. Array results are float64 `np.ndarray`. Iterative classes also set
   `self.iterations` and `self.converged`.
4. Every new package gets an `__init__.py` that re-exports its classes (like `roots/__init__.py`).
5. **Tests** go in `tests/test_<package>.py`, run with `python -m pytest -q`, and must not open windows
   (`conftest.py` already forces Agg). Each class needs at least one accuracy test against a known value,
   one test that asserts the exact definition of `error`, one error-path test, and one plot test
   (`plot(show=False)` returns Axes).
6. Docstrings in Indonesian (matching the code). Add one usage line per new class to the README
   *Fitur Utama* list. Do not touch existing `roots` code apart from adding `fixedpoint`.

### Task 0: Restore a working test environment (prerequisite, no code changes) — DONE

**Goal:** `python -m pytest -q` runs again, so the next tasks can be verified.

**Steps:** either reinstall Python 3.9 and `pip install numpy matplotlib scipy pytest`, or run
`python -m pip install matplotlib scipy pytest` with the existing Python 3.12 (also fine: `requires-python
>=3.9`). If uv becomes available, run `uv lock` and then `uv sync`.

**Acceptance:** `python -m pytest -q` from `D:\fiskom` reports **116 passed** before any new code is added.
Record the interpreter path and version.

### Task 1: Newton–Cotes integration (PDF Ch 19.3–19.5) — DONE

**Goal:** composite trapezoid, Simpson 1/3 and Simpson 3/8 rules for a function on [a, b].

**Files:**
- create `integral/__init__.py` (re-export `trapezoid`, `simpson13`, `simpson38`, and later `romberg` and `gaussquad`)
- create `integral/utils.py`
- create `integral/newtoncotes.py`
- delete the empty `integral/integral.py`
- create `tests/test_integral.py`

**Design:**
- `integral/utils.py`:
  - `validate_integral(func, a, b, n, multiple_of=1)`: `TypeError` if `func` is not callable. `ValueError` if
    `a` or `b` is not finite, if `a == b`, if `n` is not an `int` (and not `bool`), if `n < multiple_of`, or if
    `n % multiple_of != 0`. `a > b` is allowed and gives the negated integral.
  - `plot_integral(func, a, b, nodes_x, ax=None, show=True, title=...) -> (fig, ax)`: draws f on [a, b]
    (200 samples via `roots.utils.evaluate`), shades the area with `fill_between`, marks the nodes, and draws
    the y=0 line.
- Classes (each stores `func, a, b, n` as float/int):
  - `trapezoid(func, a, b, n=100)`: h = (b−a)/n, I = h[f₀/2 + Σf_i + f_n/2].
  - `simpson13(func, a, b, n=100)`: n must be even (`multiple_of=2`).
  - `simpson38(func, a, b, n=99)`: n must be a multiple of 3 (`multiple_of=3`).
  - Function values come from `roots.utils.evaluate(func, x)` on `np.linspace(a, b, n+1)`.
    A non-finite value raises `ArithmeticError`.
  - `calculate() -> (integral, error)`, where **error = Richardson estimate of the error of the n-segment
    result: `2**p / (2**p - 1) * |I_2n - I_n|`**, with p = 2 for the trapezoid rule and p = 4 for both Simpson
    rules (I_2n is computed with the same rule and 2n segments). Write this definition in each docstring.
  - `plot(ax=None, show=True)`: `plot_integral` with the n+1 nodes (for the trapezoid rule, also draw the
    straight segments between nodes).

**Acceptance criteria:**
- `trapezoid(lambda x: x**2, 0, 1, 4).calculate()` returns `(0.34375, e)` with e equal to 0.0104166…
  (equal to the true error 1/96, within 1e-12).
- With p(x) = 0.2 + 25x − 200x² + 675x³ − 900x⁴ + 400x⁵ on [0, 0.8] (exact value 1.640533…):
  `trapezoid(p,0,0.8,1)` gives 0.1728, `simpson13(p,0,0.8,2)` gives 1.367467, `simpson13(p,0,0.8,4)` gives
  1.623467, and `simpson38(p,0,0.8,3)` gives 1.519170 (each within 1e-6).
- `simpson13` and `simpson38` integrate x³ on [0, 2] to 4.0 within 1e-12, with error < 1e-12.
- `simpson13(np.sin, 0, np.pi, 100)` is within 1e-7 of 2. `trapezoid(np.sin, 0, np.pi, 100)` is within 2e-4,
  and its error is within 10% of the true error.
- `trapezoid(f, 1, 0, 10)` equals −`trapezoid(f, 0, 1, 10)`.
- `ValueError` for `simpson13(f,0,1,3)`, `simpson38(f,0,1,4)`, `n=0`, `n=2.5`, `a == b`, `a = inf`.
  `TypeError` for `func="x"`.
- Scalar-only `math.sin` works. `plot(show=False)` returns `(fig, ax)` and does not call `plt.show`.

### Task 2: ODE initial-value solvers (PDF Ch 22.2–22.5) — DONE

**Goal:** Euler, Heun (without iteration) and classic RK4 for single equations and systems.

**Files:** create `ode/__init__.py`, `ode/utils.py`, `ode/initialvalue.py`, `tests/test_ode.py`

**Design:**
- Common signature (Chapra's `rk4sys` style): `euler(dydt, tspan, y0, h)`, `heun(dydt, tspan, y0, h)`,
  `rk4(dydt, tspan, y0, h)`.
  - `dydt(t, y)` returns dy/dt. `y` is a float64 1-D array (length 1 for a scalar ODE). The return value is
    converted with `np.atleast_1d(np.asarray(..., float))`.
  - `tspan = (t0, tf)` with `tf > t0`. The number of steps is `n = ceil((tf - t0)/h)` (with a 1e-12
    tolerance), and the last step is shortened so the grid ends exactly at tf.
- `ode/utils.py`:
  - `validate_ivp(dydt, tspan, y0, h) -> (t0, tf, y0_array)`: `TypeError` if not callable. `ValueError` if
    tspan is not 2 finite numbers with tf > t0, if `h` is not finite or `h <= 0`, or if y0 is empty or not
    finite. If `dydt(t0, y0)` has a different length than y0, raise `ValueError`.
  - A shared `_integrate(step, ...)` loop. Each method only supplies its one-step formula. A non-finite
    state raises `ArithmeticError` via `roots.utils.check_finite`.
- `calculate() -> (y, error)`:
  - `y` is the solution array of shape `(n+1,)` for a scalar y0, or `(n+1, m)` for a system.
  - The time grid is stored in `self.t` (shape `(n+1,)`).
  - **error = Richardson step-doubling estimate at tf: `2**p/(2**p-1) * max|y_h(tf) − y_{h/2}(tf)|`**, with
    p = 1, 2, 4 for Euler, Heun and RK4.
- `plot(ax=None, show=True)`: one line per component against t (labels `y[0]`, `y[1]`, …), with markers
  at the grid points when n ≤ 50.

**Acceptance criteria:**
- dy/dt = 4e^{0.8t} − 0.5y, y(0) = 2, h = 1, t ∈ [0, 4] (PDF Example 22.1): `euler` gives y(4) = 56.84931
  (±1e-4), and `rk4` gives 75.43917 (±1e-4; the exact value is 75.33896).
- dy/dt = −y, y(0) = 1 on [0, 1]: errors at h = 0.1 are about 1.92e-2 (Euler), 6.6e-4 (Heun) and 3.3e-7 (RK4).
  Halving h divides the true error by about 2, 4 and 16 (assert the ratio is within [1.8, 2.2], [3.6, 4.4]
  and [14, 18]).
- The returned `error` is within ±10% of the true error at tf for all three methods in the case above
  (the reference implementation gives ratios of 1.02, 1.01 and 1.003).
- System: y'' = −y as `[y1, -y0]`, y0 = [1, 0], `rk4` with h = 0.01 on [0, 2π] gives the final state
  within 1e-8 of [1, 0]. `y.shape == (n+1, 2)` and `self.t[-1] == 2π`.
- Uneven step: `rk4(lambda t,y:-y, (0,1), 1, 0.3)` gives `t == [0, .3, .6, .9, 1.0]` and y(1) within 1e-4 of e⁻¹.
- `ValueError` for h ≤ 0, tf ≤ t0, wrong-length dydt output, and NaN in y0. `TypeError` for a non-callable dydt.
  `ArithmeticError` for blow-up: `rk4(lambda t,y: y**2, (0, 2), 1, 0.1)` reaches inf, because the exact
  solution is singular at t = 1.
- `plot(show=False)` returns `(fig, ax)` with one line per component.

### Task 3: Polynomial interpolation (PDF Ch 17.2–17.3) — DONE

**Goal:** Newton divided-difference and Lagrange interpolating polynomials.

**Files:** create `interpolate/__init__.py`, `interpolate/utils.py`, `interpolate/polynomial.py`,
`tests/test_interpolate.py`

**Design:**
- `newtint(x, y, xq)` and `lagrange(x, y, xq)`: `x`, `y` are data (n ≥ 2 points, any order). `xq` is a scalar
  or an array of query points.
- `interpolate/utils.py` `validate_data(x, y) -> (x_arr, y_arr)`: 1-D, equal length ≥ 2, all finite, and
  **distinct x** (otherwise `ValueError`). `xq` must also be finite.
- `newtint` computes the divided-difference coefficients b₀…b_{n−1} once (stored in `self.coefficients`).
- `calculate() -> (value, error)`:
  - `value` is p_{n−1}(xq), a float for a scalar xq or an ndarray for an array xq.
  - **error = |p_{n−1}(xq) − p_{n−2}(xq)|**, i.e. the magnitude of the last Newton term
    |b_{n−1} Π_{i<n−1}(xq − x_i)| (Chapra's error estimate for the lower-order polynomial).
  - `lagrange` must return the same value and error definition (compute p_{n−2} by dropping the last data point).
  - Same shape as `value`.
- `plot(ax=None, show=True)`: data points (markers), the polynomial on [min(x, xq), max(x, xq)]
  (200 samples), and the query point(s) marked in red.

**Acceptance criteria:**
- ln data x = [1, 4, 6], y = ln x, xq = 2: value 0.5658444 (±1e-6).
- x = [1, 4, 6, 5]: value 0.6287686 (±1e-6) and error 0.0629242 (±1e-6), for both classes.
- `lagrange` and `newtint` agree within 1e-12 on random data (seeded, 6 points) at 20 query points.
- The polynomial passes through every data point (residual < 1e-12). Interpolating a cubic from 4 points is
  exact at off-node points (< 1e-10), with error ≈ 0 when ≥ 5 points are used.
- An array `xq` returns arrays of the same shape.
- `ValueError` for duplicate x, unequal lengths, a single point, NaN in the data, or a 2-D x.
- `plot(show=False)` returns `(fig, ax)`.

### Task 4: Romberg integration and Gauss–Legendre quadrature (PDF Ch 20.2–20.3) — DONE

Depends on Task 1.

**Goal:** high-accuracy integration of functions.

**Files:** create `integral/quadrature.py`, update `integral/__init__.py`, extend `tests/test_integral.py`

**Design:**
- `romberg(func, a, b, epsilon=1e-8, max_iterations=20)`: validate with `validate_integral(func, a, b, 1)`
  plus `roots.utils.validate_common(func, epsilon, max_iterations)`. Builds the Romberg table from
  trapezoid estimates with n = 1, 2, 4, …, 2^k. Each new row is extrapolated with
  I_{j,k} = (4^k I_{j+1,k−1} − I_{j,k−1})/(4^k − 1).
  - **error = relative change of the best estimate: `relative_error(I_new, I_prev)`**, tested after each new
    row is built (so the last row can converge, see I-1).
  - Sets `iterations` (rows added after the first), `converged`, and `self.table` (list of rows). At the limit
    it warns via `warn_max_iterations`.
- `gaussquad(func, a, b, n=3)`: n-point Gauss–Legendre, using `numpy.polynomial.legendre.leggauss(n)` mapped
  to [a, b]. `n` is an int in 1…100.
  - **error = |G_{n+1} − G_n|** (the difference from one more point).
- `plot()` for both uses `plot_integral` (Romberg marks the nodes of the finest trapezoid level, Gauss marks
  the Gauss points).

**Acceptance criteria:**
- With p(x) from Task 1 on [0, 0.8]: `romberg(p, 0, 0.8, 1e-8)` gives 1.6405333 (±1e-7) with
  `converged is True` and `iterations == 3`. `gaussquad(p,0,0.8,2)` gives 1.822578 (±1e-6), and
  `gaussquad(p,0,0.8,3)` gives 1.6405333 (±1e-7) because 3 points are exact for degree ≤ 5.
- `romberg(np.exp, 0, 1)` is within 1e-10 of e − 1. `romberg(..., max_iterations=1)` emits a `RuntimeWarning`
  with `converged is False` and `iterations == 1`.
- `romberg` error for a degree-3 polynomial is < 1e-12 once converged. `gaussquad` returns its error exactly
  as defined (assert equality against a manual `leggauss(n+1)` computation).
- `ValueError` for `epsilon=0`, `max_iterations=0`, `gaussquad(n=0)`, `n=2.5`, `a == b`.
- `plot(show=False)` works for both.

### Task 5: Fixed-point iteration (PDF Ch 6.1) — DONE

**Goal:** the last basic open root method missing from Ch 6.

**Files:** modify `roots/openmethod.py` (add a class at the end, without touching existing classes),
`roots/__init__.py` (re-export), and `tests/test_open_methods.py` (new tests in a separate block; existing
tests unchanged).

**Design:**
- `fixedpoint(g, x_0, epsilon=0.001, max_iterations=1000)` solves x = g(x) by x_{i+1} = g(x_i).
  - `validate_common(g, ...)`.
  - **error = `relative_error(x_new, x_old)`**, tested right after each new iterate (so the last iteration can
    converge).
  - A non-finite iterate raises `ArithmeticError` (`check_finite`). At the limit it warns via
    `warn_max_iterations` and returns the last iterate.
  - Sets `iterations` and `converged`.
- `plot(ax=None, show=True)`: uses `plot_result` with f(x) = g(x) − x on `plot_range(x_0 − 1, x_0 + 1, root)`,
  so the root marker sits on y = 0.

**Acceptance criteria:**
- `fixedpoint(lambda x: np.exp(-x), 0, 1e-8).calculate()[0]` is within 1e-7 of 0.56714329 (PDF Example 6.1).
- `fixedpoint(lambda x: np.exp(-x), 0, 1e-8, max_iterations=k)`, where k is the iteration count of the
  converged run (35 in a reference implementation), also returns `converged is True` with no warning (guards against the I-1 pattern).
- After exactly 1 iteration from x_0 = 0, the root is `g(0) = 1.0` (assert equality) and the error is
  `relative_error(1.0, 0.0)`.
- A divergent map `g(x) = 2x + 1` from x_0 = 1 with `max_iterations=5` warns and returns
  `converged is False, iterations == 5`. `g(x) = x**2` from 10 raises `ArithmeticError`.
- `ValueError`/`TypeError` for bad `epsilon`, `max_iterations` or `g`. Re-exported from `roots`.
- The 116 existing tests still pass. `plot(show=False)` returns `(fig, ax)` with the root marker at x = root.

### Overall acceptance

`python -m pytest -q` passes: the existing 116 tests plus the new tests. `from integral import trapezoid,
simpson13, simpson38, romberg, gaussquad`, `from ode import euler, heun, rk4`, `from interpolate import newtint,
lagrange` and `from roots import fixedpoint` all work from the project root. The README *Fitur Utama* lists the
new methods.

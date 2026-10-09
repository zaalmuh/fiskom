# Fiskom: Test Report (F-1 fix verification)

Focused check of the small fix pass after the bug-fix-pass report: fixedpoint `abs_epsilon` (F-1), the removal of
`step_error`, and the docs changes. Date: 2026-10-09. I modified no source, test or config file. All throwaway
scripts and mutated copies are in the session scratchpad (`...\scratchpad\t4\`), not in the repo.
Baselines: `scratchpad\t3\mut0` (the code as of the previous report, pre-F-1 fix; I diffed it against the repo
and only `roots/openmethod.py` fixedpoint, `roots/utils.py` `step_error`, `tests/test_open_methods.py`, README
and PROJECT.md differ) and `scratchpad\t2\mut` (before the bug-fix pass, i.e. before N-2).

History: round 1 found I-1 to I-6 (root finders). Round 2 verified Tasks 0–5 and found N-1 to N-9 plus test
gaps. Round 3 verified the bug-fix pass (14 of 15 items fixed, N-5 accepted) and found F-1 to F-7. This round
(4) verifies the F-1 fix and the docs changes.

## 1. Environment

| Item | Value |
|---|---|
| OS | Windows 10 Pro 10.0.19045 |
| Interpreter | `D:\fiskom\.venv\Scripts\python.exe`, Python 3.12.7 |
| Packages | numpy 2.5.3, matplotlib 3.11.2, scipy 1.18.1, pytest 9.1.1 |
| `uv` | not installed. `python` on PATH is the Microsoft Store alias. |

## 2. Commands run

```
D:\fiskom\.venv\Scripts\python.exe -m pytest -q                 # cwd D:\fiskom       -> 428 passed in 3.26s
D:\fiskom\.venv\Scripts\python.exe -m pytest -q -W error        # cwd D:\fiskom       -> 428 passed in 3.28s
D:\fiskom\.venv\Scripts\python.exe -m pytest -q D:/fiskom       # cwd C:\             -> 428 passed in 3.43s
D:\fiskom\.venv\Scripts\python.exe -m pytest -q                 # cwd D:\fiskom\tests -> 428 passed in 3.26s
pytest --co per file: bracket 98, open 85, plotting 53, integral 80, ode 63, interpolate 49  (= 428)
README example (Agg)                          -> prints exactly the README output
examples/false_position_demo.py (Agg, cwd C:\) -> exit 0, 2.0945433871432475
notebook.ipynb, 4 code cells (% lines stripped) -> run without error
scratchpad\t4: probe.py, probe2.py (fixedpoint probes, run on current, t3\mut0 and t2\mut),
               t3\bitcmp.py (1,876 runs, compared with t3\new.json), recheck.py (F-3..F-7), mutate.py (24 mutants)
```

## 3. F-1 verification

The new rule (`roots/openmethod.py:475-490`): converged when `relative_error(x_new, x_old) < epsilon`, else
when `|x_new − x_old| < abs_epsilon` (then `error` = absolute step). `abs_epsilon=1e-15` is the last parameter,
validated at `:439-444`, stored at `:449` and listed in `_inputs` (`:435`).

| Claim | My result | Verdict |
|---|---|---|
| F-1 repro / (a) `fixedpoint(lambda x: (x+1e-10)/2, 1e-9)` | `(1.0005493164062501e-10, 5.49e-4)`, 14 iterations, converged. Identical to the pre-N-2 code (t2). Pre-F-1 code (t3): `(5.5e-10, 4.5e-10)` after 1 iteration. | **confirmed** |
| (b) `fixedpoint(lambda x: x/2, 1, 1e-8)` | `(8.881784197001252e-16, 8.88e-16)`, 50 iterations, converged, no warning (also under `simplefilter("error")`) | **confirmed** |
| (c) Example 6.1 `fixedpoint(lambda x: np.exp(-x), 0, 1e-8)` | `(0.5671432919855762, 7.68e-09)`, 35 iterations | **confirmed** |
| (d) invalid `abs_epsilon` | `"a"`, `None`, `0`, `-1e-6`, `nan`, `inf` and also `-0.0` → `ValueError`. `"1e-3"` and `np.float64` are accepted; `True` is accepted as 1.0 (same as brent and `epsilon`). | **confirmed** |

**Probes of the new stopping rule** (g(x) = (x + r)/2 from x_0 = 10r, epsilon = 1e-3 unless stated):

| Case | Result | Assessment |
|---|---|---|
| r = 1e-9, 1e-11, 1e-12, −1e-10, −1e-12 | rel. error 5.5e-4 in 14 iterations, identical to pre-N-2 | relative accuracy kept, sign symmetric |
| r = 3e-13 / 1e-13 / 1e-14 / 1e-15 / −1e-15 / 1e-16 | rel. error 0.22 % / 0.88 % / 7 % / 56 % / 56 % / 450 % (1 iteration) | degrades below abs_epsilon/epsilon = 1e-12, as PROJECT.md §2.7 says |
| r + 0.9(x − r), epsilon 1e-6, r = ±1e-12 | stops on the absolute test after 307 iterations, rel. error 0.9 % | below abs_epsilon/epsilon = 1e-9, as documented |
| slow contraction, r = 1e-10…3e-12, L = 0.5 / 0.9 / 0.99 | rel. error 5.5e-4 / 8.6e-3 / 0.11, **identical to the pre-N-2 code** | inherent step-based understatement (documented), no regression |
| large epsilon: `x/2`, eps 0.5 → `(8.9e-16, 8.9e-16)`, 50 it. `(x+1e-10)/2`, eps 0.9 → 31 it.; eps 1.5 → 1 it. `x/2`, eps 0.99, abs 1e-300 → converges at 7.5e-301 in 997 it. | consistent: the absolute test only fires when the relative one cannot |
| 0.99x from 1, eps 1e-8 | 1000 iterations → warning, `converged False`. With `max_iterations=5000`: 2,980 iterations, 9.8e-14 | matches §2.7 ("about 2,980"). Note: with defaults this now warns, while the pre-F-1 code "converged" at 9.9e-4 after 688 iterations; the new behavior is more honest. |
| stalled step far from the root: `x + 1e-16(5 − x)` from 1, eps 1e-12 | stops at 1.0 after 1 iteration | same in all three versions: the **relative** test already accepts any step below epsilon·\|x\|. The "either" rule adds early stops only when \|x_new\| < abs_epsilon/epsilon ≈ 1e-12 |
| stall near 0: `x − 1e-16(x − 1e-3)` from 0 | stops at 1e-19 after 1 iteration (pre-F-1: same; pre-N-2: "converged" at 1e-16 after 1000) | wrong in every version; step-based limitation |
| `x + 0.5x(1 − x) [+ 1e-17]` from x_0 = 0 or 1e-18 | stops at ≈1e-17 (a genuine but repelling fixed point near 0, \|g(x) − x\| ≈ 1e-17). Pre-N-2 escaped to the attracting root ≈1. From 1e-14 all versions find ≈1. | info only (G-3) |
| positional `fixedpoint(g, 0, 1e-8, 50)` | `max_iterations = 50`, `abs_epsilon = 1e-15`, Example 6.1 result. 5 positional args work, 6 → `TypeError`. | compatible |
| `plot()` after `s.abs_epsilon = 1e-6` | recomputes once: (8.9e-16, 50 it.) → (9.54e-7, 20 it.); a second `plot()` does not recompute | correct |

**F-1: FIXED.**

## 4. Nothing else changed

- `step_error`: no reference left anywhere in the repo (`.py`, `.ipynb`, examples, tests). Only this report
  mentioned it. `roots/utils.py` line numbers in PROJECT.md §2.0/§2.11 still match after the removal.
- `t3\bitcmp.py` (1,876 runs: all 7 root finders × 14 functions × 6 tolerances × 3 limits, fixedpoint on
  exp/cos/sqrt maps, all integration, ODE and interpolation classes) on the current code is **identical,
  value for value, to the result I recorded for the previous round** (`t3\new.json`, 0 differences). So
  the other 16 classes, and fixedpoint away from 0, are unchanged.
- Test files: only `tests/test_open_methods.py` changed (+2 tests, +6 parametrized cases, 2 assertions
  tightened), which accounts for 420 → 428.

## 5. Docs check

| Item | Status |
|---|---|
| PROJECT.md §2.7 (signature, validation, stopping rule, error meaning, (a)/(b)/(c) values, 1e-12 threshold, 2,980 iterations, positional compatibility) | accurate, all values reproduced exactly |
| §2.0 relative-error bullet (fixedpoint's second absolute test) | accurate |
| §2.12 "428 tests", "recomputation tested directly for 13 classes … dropping some other input would not be caught" | accurate (docs nit from round 3 **fixed**) |
| §3.1 N-2 row (mentions the replaced first fix) | accurate |
| §3.3 "attributes reassigned after `__init__` are not re-validated" with the simpson13, ODE `y0` and romberg examples | accurate, my repros give exactly those results |
| Test counts: §1 header 428, §1.3 428, layout `test_open_methods.py # 85 tests`, Task notes "420 (428 after F-1)" | all match |
| README lines 10–12 (fixedpoint signature, error meaning), 61–62 (error paragraph), 70–71 (reassignment note) | accurate (README "error relatif" nit **fixed**) |
| §2.0 line 152: "converged after every new estimate … (all root finders and Romberg)" | **still open** (Romberg tests only from row 2, as §2.8 says). Trivial. |
| Line endings | PROJECT.md is now LF (0 CR); README and the sources are CRLF as before. Harmless. |

## 6. Mutation check

24 mutants on the fixedpoint changes, each run with `pytest -q -x` on a scratch copy (`t4\mut`).
**16 killed, 8 survived; 3 of the survivors are (nearly) equivalent.**

Killed: dropping the absolute test, `error` staying relative in the absolute branch, absolute test using
`epsilon` (the old coupling), step measured from `x_0`, defaults 1e-12 and 1e-6, the three validation weakenings
(`< 0`, no `isfinite`, no `TypeError` catch), ignoring the parameter, relative_error arguments swapped, reverting
to the F-1 bug (`|x| <= epsilon` switch), `converged False` in the absolute branch, threshold ×1e3 and ×1e-3,
`error = step/2`.

Equivalent: `step < abs_epsilon` → `<=`, `error < epsilon` → `<=`, and `step < abs_epsilon·max(1, |x|)` (differs
only when epsilon < 1e-15).

**Real survivors (5)**, see G-1:
1. absolute test on `|x_new|` instead of the step (indistinguishable with g = x/2, where step = |x_new|);
2. default `abs_epsilon` 1e-15 → 1e-18 (no test pins the default; the tests compare with `solver.abs_epsilon`);
3. `'abs_epsilon'` dropped from `_inputs` (the recompute test changes only `max_iterations` for fixedpoint;
   my probe shows the real code does recompute);
4. signature `(…, epsilon, abs_epsilon, max_iterations)`: positional compatibility, claimed in §2.7, is not
   tested;
5. absolute test before the relative test (changes `error` when both fire, e.g. epsilon = 1e-15).

## 7. Status of all findings

| # | Finding | Status |
|---|---|---|
| F-1 | fixedpoint accepted small nonzero roots after one step | **FIXED** (§3) |
| F-2 | test gaps from mutation testing (`_inputs` per class, cache internals, Romberg min-iteration boundary, inf in bracket, secant, brent linear-only, `validate_number` bool) | **still open, deferred by the user.** Re-checked: no test file except `test_open_methods.py` changed, so these survivors stand. The `step_error` threshold survivor no longer applies (function removed). |
| F-3 | reassigned attributes not re-validated | **accepted limitation (documented)** in PROJECT.md §3.3 and README. Repros unchanged: simpson13 `n=3` → 3.0947, ODE `y0` array → component 0 only, `y0 = 2.0` → `AttributeError`. |
| F-4 | Romberg false convergence when f vanishes at all T(4) nodes | **still open (info), deferred.** Unchanged: `(0.0, 0.0)`, 2 iterations, converged. |
| F-5 | NaN at a bisection midpoint now raises | **still open (info), deferred.** Unchanged: `ArithmeticError` at f(0.0). |
| F-6 | cache edge cases (array-valued `__eq__`, closures) | **still open (info), deferred.** Unchanged: "truth value of an array" `ValueError`. |
| F-7 | false position stalls when \|f(a)\|/\|f(b)\| > 2^53 | **still open (info), deferred.** Unchanged: `(0.0, 1.0)` after 1000 iterations with a warning. |
| Docs nits (round 3) | §2.12 "every class"; README "error relatif"; §2.0 Romberg | **2 of 3 fixed**; §2.0 line 152 still says "(all root finders and Romberg)". |

## 8. New findings (most severe first)

**G-1 (low): test gaps in the new fixedpoint code** (the 5 real mutation survivors in §6). Suggested tests:
`fixedpoint(g, 0, 1e-8, 50)` checking `max_iterations == 50` and `abs_epsilon == 1e-15` (pins positional order
and the default); a root-at-0 case where step ≠ |x_new| (e.g. g = −x/2 or 0.9x with an exact iteration count);
add `("fixedpoint", "abs_epsilon", …)` to the recompute parametrization; one case where both tests fire
(e.g. Example 6.1 with epsilon = 1e-15, expecting the relative step as `error`).

**G-2 (info): relative accuracy below ~abs_epsilon/epsilon degrades gradually**, down to a 1-step acceptance at
r = 1e-16 (450 % off). This is the documented design trade-off (§2.7: "pass a smaller abs_epsilon for tinier
roots"), not a bug.

**G-3 (info): the absolute test can accept a repelling fixed point at 0** when x_0 is within about abs_epsilon of
it (`g = x + 0.5x(1−x)`, x_0 = 1e-18 → 1.5e-18, while the attracting root is 1). The accepted value is a genuine
fixed point. The pre-N-2 code escaped to 1. Contrived.

**G-4 (info): `abs_epsilon=True` is accepted as 1.0**, consistent with brent and `epsilon` but not with `x_0`
(which rejects bool).

## 9. Verdict

**PASS.** F-1 is fixed: small nonzero roots get the same relative accuracy as before N-2 (bit-identical result
for the F-1 repro), a root at 0 still converges, and the claims (a)–(d) hold exactly. The new parameter is
validated, positional-compatible and part of the plot cache. Removing `step_error` broke nothing. All other
classes give results identical to the previous round. 428 tests pass, also under `-W error` and from other
working directories. The docs changes are accurate; one trivial §2.0 nit remains. F-3 is now a documented
limitation. F-2 and F-4 to F-7 are unchanged and deferred by the user.

Optional follow-ups: G-1 tests; the §2.0 Romberg wording.

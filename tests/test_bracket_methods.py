import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

from cases import CASES, CASE_IDS, cubic, CUBIC_ROOT
from roots.bracketmethod import bisection, falseposition
from roots.openmethod import brent

BRACKET_CLASSES = [bisection, falseposition, brent]
BRACKET_IDS = ["bisection", "falseposition", "brent"]


# ---------- konvergensi ----------

@pytest.mark.parametrize("name, f, df, bracket, guess, true_root", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("cls", [bisection, falseposition], ids=["bisection", "falseposition"])
def test_residual_methods_converge(cls, name, f, df, bracket, guess, true_root):
    solver = cls(f, *bracket, epsilon=1e-10)
    out = solver.calculate()
    assert isinstance(out, tuple) and len(out) == 2
    root, error = out
    assert abs(root - true_root) < 1e-8
    # error untuk bisection/false position adalah residual |f(root)|
    assert error == pytest.approx(abs(f(root)))
    assert error < 1e-10
    assert solver.converged is True
    assert 1 <= solver.iterations <= solver.max_iterations


@pytest.mark.parametrize("name, f, df, bracket, guess, true_root", CASES, ids=CASE_IDS)
def test_brent_converges(name, f, df, bracket, guess, true_root):
    solver = brent(f, *bracket)
    out = solver.calculate()
    assert isinstance(out, tuple) and len(out) == 2
    root, error = out
    assert abs(root - true_root) < 1e-6
    assert abs(root - brentq(f, *bracket)) < 1e-6
    assert solver.converged is True
    assert solver.iterations <= solver.max_iterations


def test_brent_tight_tolerance():
    root, error = brent(cubic, 2, 4, epsilon=1e-14, abs_epsilon=1e-14).calculate()
    assert abs(root - CUBIC_ROOT) < 1e-12


@pytest.mark.parametrize("cls", BRACKET_CLASSES, ids=BRACKET_IDS)
def test_returns_float64(cls):
    root, error = cls(cubic, 2, 4).calculate()
    assert type(root) in (float, np.float64)
    assert type(error) in (float, np.float64)


def test_bisection_tight_tolerance_float64():
    solver = bisection(cubic, 2, 4, 1e-12)
    root, error = solver.calculate()
    assert abs(root - CUBIC_ROOT) < 1e-10
    assert solver.iterations < 100


def test_bisection_reversed_interval():
    root, error = bisection(cubic, 4, 2, 1e-10).calculate()
    assert abs(root - CUBIC_ROOT) < 1e-8


def test_falseposition_returns_last_estimate_at_limit():
    solver = falseposition(cubic, 2, 4, 1e-12, max_iterations=5)
    with pytest.warns(RuntimeWarning):
        root, error = solver.calculate()
    assert solver.converged is False
    assert solver.iterations == 5
    assert error == pytest.approx(abs(cubic(root)))
    # Ulangi iterasinya untuk mendapatkan bracket terakhir
    a, b = 2.0, 4.0
    for _ in range(5):
        c = b - cubic(b) * (a - b) / (cubic(a) - cubic(b))
        if np.sign(cubic(c)) != np.sign(cubic(a)):
            b = c
        else:
            a = c
    assert root == pytest.approx(c)
    assert abs(cubic(root)) < abs(cubic((a + b) / 2))


# ---------- titik ujung dan validasi ----------

@pytest.mark.parametrize("cls", BRACKET_CLASSES, ids=BRACKET_IDS)
@pytest.mark.parametrize("a, b", [(2, 4), (0, 2)])
def test_endpoint_root(cls, a, b):
    solver = cls(lambda x: x - 2, a, b)
    out = solver.calculate()
    assert out == (2.0, 0.0)
    assert isinstance(out, tuple)
    assert solver.converged is True


@pytest.mark.parametrize("cls", BRACKET_CLASSES, ids=BRACKET_IDS)
@pytest.mark.parametrize("kwargs", [{"epsilon": 0}, {"epsilon": -1e-3}, {"max_iterations": 0},
                                    {"max_iterations": 2.5}],
                         ids=["eps0", "eps_neg", "maxit0", "maxit_float"])
def test_invalid_parameters(cls, kwargs):
    with pytest.raises(ValueError):
        cls(cubic, 2, 4, **kwargs)


@pytest.mark.parametrize("cls", BRACKET_CLASSES, ids=BRACKET_IDS)
def test_non_callable_func(cls):
    with pytest.raises(TypeError):
        cls("x", 2, 4)


@pytest.mark.parametrize("cls", BRACKET_CLASSES, ids=BRACKET_IDS)
def test_degenerate_interval(cls):
    with pytest.raises(ValueError):
        cls(cubic, 3, 3).calculate()


@pytest.mark.parametrize("cls", BRACKET_CLASSES, ids=BRACKET_IDS)
def test_same_sign_bracket(cls):
    with pytest.raises(ValueError):
        cls(lambda x: x**2 + 1, -1, 1).calculate()


@pytest.mark.parametrize("cls", BRACKET_CLASSES, ids=BRACKET_IDS)
def test_non_finite_endpoint(cls):
    with pytest.raises(ValueError):
        cls(lambda x: np.log(x) if x > 0 else -np.inf, 0, 2).calculate()


@pytest.mark.parametrize("cls", BRACKET_CLASSES, ids=BRACKET_IDS)
def test_iteration_limit_warns(cls):
    solver = cls(cubic, 2, 4, 1e-15, max_iterations=2)
    with pytest.warns(RuntimeWarning, match="Iterasi maksimum"):
        out = solver.calculate()
    assert isinstance(out, tuple) and len(out) == 2
    assert solver.converged is False
    assert solver.iterations <= 2


def test_no_warning_when_converged():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bisection(cubic, 2, 4, 1e-6).calculate()
        falseposition(cubic, 2, 4, 1e-6).calculate()
        brent(cubic, 2, 4).calculate()


def test_package_reexports():
    import roots
    assert roots.bisection is bisection
    assert roots.brent is brent
    assert set(roots.__all__) == {"bisection", "falseposition", "newtraph", "secant",
                                  "modifiedsecant", "brent", "fixedpoint"}


# ---------- regresi: I-1 .. I-5 dan celah test ----------

import math  # noqa: E402


def nan_inside(x):
    """f bernilai NaN di (0.4, 0.6) dan x - 0.5 di luar interval itu."""
    return math.nan if 0.4 < x < 0.6 else x - 0.5


@pytest.mark.parametrize("cls", BRACKET_CLASSES, ids=BRACKET_IDS)
def test_nan_inside_bracket_raises(cls):
    # I-2: NaN di dalam bracket tidak boleh menghasilkan konvergensi palsu / iterasi sia-sia
    with pytest.raises(ArithmeticError):
        cls(nan_inside, 0, 1).calculate()


@pytest.mark.parametrize("cls", BRACKET_CLASSES, ids=BRACKET_IDS)
@pytest.mark.parametrize("a, b", [(-math.inf, 3), (-3, math.inf), (math.nan, 3)],
                         ids=["a_neg_inf", "b_inf", "a_nan"])
def test_non_finite_interval_endpoint(cls, a, b):
    # I-4: batas interval tak hingga ditolak
    with pytest.raises(ValueError):
        cls(math.atan, a, b).calculate()


def test_brent_converges_on_last_allowed_iteration():
    # I-1: hasil iterasi terakhir yang diizinkan tetap diuji
    ref = brent(cubic, 2, 4, 1e-12, 1e-12)
    ref.calculate()
    k = ref.iterations
    solver = brent(cubic, 2, 4, 1e-12, 1e-12, max_iterations=k)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = solver.calculate()
    assert solver.converged is True
    assert solver.iterations == k
    assert out == ref._result


def test_brent_exact_hit_error_is_zero():
    # I-3: tebakan tepat di akar -> error 0.0 (bukan |s_bis| yang lama)
    solver = brent(lambda x: x, -1, 2)
    assert solver.calculate() == (0.0, 0.0)
    assert solver.converged is True


@pytest.mark.parametrize("name, f, df, bracket, guess, true_root", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("max_iterations", [1, 2, 3, 4])
def test_brent_error_is_half_bracket_at_limit(max_iterations, name, f, df, bracket, guess,
                                              true_root):
    # I-3: di batas iterasi, error = setengah lebar bracket akhir, jadi akar sejati ada di
    # [root - 2*error, root + 2*error]. (Kode lama mengembalikan langkah terakhir |s_cur|:
    # untuk exp(x) - 10 dengan max_iterations=1 error 0.305 padahal akar berjarak 2.0.)
    solver = brent(f, *bracket, 1e-15, 1e-15, max_iterations=max_iterations)
    with pytest.warns(RuntimeWarning):
        root, error = solver.calculate()
    assert error > 0
    assert abs(root - true_root) <= 2 * error
    assert solver.iterations == max_iterations


@pytest.mark.parametrize("name, f, df, bracket, guess, true_root", CASES, ids=CASE_IDS)
def test_brent_error_brackets_true_root(name, f, df, bracket, guess, true_root):
    root, error = brent(f, *bracket, 1e-10, 1e-10).calculate()
    assert error < (1e-10 + 1e-10 * abs(root)) / 2
    assert abs(root - true_root) <= 2 * error + 1e-15


def test_brent_uses_interpolation():
    # Bisection murni butuh sekitar 41 iterasi untuk lebar 2 -> 1e-12; Brent jauh lebih sedikit
    solver = brent(cubic, 2, 4, epsilon=1e-12, abs_epsilon=1e-12)
    root, error = solver.calculate()
    assert abs(root - CUBIC_ROOT) < 1e-11
    assert solver.iterations <= 10


@pytest.mark.parametrize("abs_epsilon", ["a", None, 0, -1e-6, math.nan, math.inf])
def test_brent_invalid_abs_epsilon(abs_epsilon):
    # I-5: abs_epsilon divalidasi seperti epsilon
    with pytest.raises(ValueError):
        brent(cubic, 2, 4, abs_epsilon=abs_epsilon)


@pytest.mark.parametrize("cls", BRACKET_CLASSES, ids=BRACKET_IDS)
def test_iteration_limit_counts_exactly(cls):
    solver = cls(cubic, 2, 4, 1e-15, max_iterations=2)
    with pytest.warns(RuntimeWarning, match="Iterasi maksimum"):
        solver.calculate()
    assert solver.iterations == 2

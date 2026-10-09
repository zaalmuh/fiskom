import warnings

import numpy as np
import pytest

from cases import CASES, CASE_IDS, cubic, dcubic, CUBIC_ROOT
from roots.openmethod import newtraph, secant, modifiedsecant


def make_solver(cls, f, df, guess, **kwargs):
    if cls is newtraph:
        return newtraph(f, guess, df, **kwargs)
    if cls is secant:
        return secant(f, guess, guess + 0.5, **kwargs)
    return modifiedsecant(f, guess, **kwargs)


OPEN_CLASSES = [newtraph, secant, modifiedsecant]
OPEN_IDS = ["newtraph", "secant", "modifiedsecant"]


# ---------- konvergensi ----------

@pytest.mark.parametrize("name, f, df, bracket, guess, true_root", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("cls", OPEN_CLASSES, ids=OPEN_IDS)
def test_open_methods_converge(cls, name, f, df, bracket, guess, true_root):
    solver = make_solver(cls, f, df, guess, epsilon=1e-10)
    out = solver.calculate()
    assert isinstance(out, tuple) and len(out) == 2
    root, error = out
    assert abs(root - true_root) < 1e-8
    assert error < 1e-10
    assert solver.converged is True
    assert 1 <= solver.iterations <= solver.max_iterations
    assert type(root) in (float, np.float64)


def test_modifiedsecant_default_tolerance():
    root, error = modifiedsecant(cubic, 4).calculate()
    assert abs(root - CUBIC_ROOT) < 1e-3


def test_modifiedsecant_returns_new_iterate():
    # Hasil harus iterasi terbaru, bukan iterasi sebelumnya
    solver = modifiedsecant(cubic, 4, epsilon=1e-6)
    root, error = solver.calculate()
    assert abs(cubic(root)) < 1e-5


def test_newtraph_default_example():
    root, error = newtraph(cubic, 3, dcubic, 0.01).calculate()
    assert abs(root - CUBIC_ROOT) < 1e-3


def test_secant_returns_tuple_on_convergence():
    out = secant(cubic, 2, 3, 1e-5).calculate()
    assert isinstance(out, tuple) and len(out) == 2
    assert abs(out[0] - CUBIC_ROOT) < 1e-5


# ---------- jumlah iterasi ----------

def test_newtraph_max_iterations_one():
    solver = newtraph(cubic, 3, dcubic, 1e-12, max_iterations=1)
    with pytest.warns(RuntimeWarning):
        out = solver.calculate()
    assert isinstance(out, tuple) and len(out) == 2
    # tepat satu langkah Newton dari x = 3
    assert out[0] == pytest.approx(3 - cubic(3) / dcubic(3))
    assert solver.iterations == 1
    assert solver.converged is False


def test_newtraph_runs_exactly_max_iterations():
    solver = newtraph(cubic, 3, dcubic, 1e-300, max_iterations=3)
    with pytest.warns(RuntimeWarning):
        root, error = solver.calculate()
    x = 3.0
    for _ in range(3):
        x = x - cubic(x) / dcubic(x)
    assert root == pytest.approx(x)
    assert solver.iterations == 3


@pytest.mark.parametrize("cls", OPEN_CLASSES, ids=OPEN_IDS)
def test_iteration_limit_warns(cls):
    solver = make_solver(cls, cubic, dcubic, 10.0, epsilon=1e-15, max_iterations=1)
    with pytest.warns(RuntimeWarning, match="Iterasi maksimum"):
        out = solver.calculate()
    assert isinstance(out, tuple) and len(out) == 2
    assert solver.converged is False
    assert solver.iterations <= 1


def test_no_warning_when_converged():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        newtraph(cubic, 3, dcubic, 1e-8).calculate()
        secant(cubic, 2, 3, 1e-8).calculate()
        modifiedsecant(cubic, 3, epsilon=1e-8).calculate()


# ---------- validasi input ----------

@pytest.mark.parametrize("cls", OPEN_CLASSES, ids=OPEN_IDS)
@pytest.mark.parametrize("kwargs", [{"epsilon": 0}, {"max_iterations": 0}], ids=["eps0", "maxit0"])
def test_invalid_parameters(cls, kwargs):
    with pytest.raises(ValueError):
        make_solver(cls, cubic, dcubic, 3.0, **kwargs)


@pytest.mark.parametrize("cls", OPEN_CLASSES, ids=OPEN_IDS)
def test_non_callable_func(cls):
    with pytest.raises(TypeError):
        make_solver(cls, "x**2", dcubic, 3.0)


def test_newtraph_non_callable_derivative():
    with pytest.raises(TypeError):
        newtraph(cubic, 3, 5.0)


def test_secant_equal_guesses():
    with pytest.raises(ValueError):
        secant(cubic, 2, 2)


def test_modifiedsecant_zero_delta():
    with pytest.raises(ValueError):
        modifiedsecant(cubic, 3, delta=0)


# ---------- pembagian dengan nol dan divergensi ----------

def test_newtraph_zero_derivative():
    with pytest.raises(ZeroDivisionError):
        newtraph(lambda x: x**2 - 1, 0, lambda x: 2*x).calculate()


def test_secant_flat_function():
    with pytest.raises(ZeroDivisionError):
        secant(lambda x: 5.0, 1, 2).calculate()


def test_modifiedsecant_flat_function():
    with pytest.raises(ZeroDivisionError):
        modifiedsecant(lambda x: 5.0, 1).calculate()


def test_newtraph_divergence_raises():
    # f(x) = exp(x) dengan f'(x) yang salah membuat iterasi meledak ke tak hingga
    with pytest.raises(ArithmeticError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            newtraph(lambda x: np.exp(x), 0, lambda x: 1e-310).calculate()


# ---------- akar di x = 0 ----------

def test_newtraph_root_at_zero_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solver = newtraph(lambda x: x, 1, lambda x: 1.0)
        root, error = solver.calculate()
    assert root == 0.0
    assert solver.converged is True


@pytest.mark.parametrize("cls", OPEN_CLASSES, ids=OPEN_IDS)
def test_root_at_zero(cls):
    f = lambda x: x**3 + x  # noqa: E731
    df = lambda x: 3*x**2 + 1  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        root, error = make_solver(cls, f, df, 0.5, epsilon=1e-10).calculate()
    assert abs(root) < 1e-8


@pytest.mark.parametrize("cls", OPEN_CLASSES, ids=OPEN_IDS)
def test_exact_root_at_start(cls):
    # f(x0) = 0 dan f'(x0) = 0: harus langsung kembali, bukan ZeroDivisionError
    f = lambda x: (x - 1)**2  # noqa: E731
    df = lambda x: 2*(x - 1)  # noqa: E731
    if cls is secant:
        solver = secant(f, 0.5, 1.0)
    else:
        solver = make_solver(cls, f, df, 1.0)
    root, error = solver.calculate()
    assert root == 1.0


# ---------- fixedpoint (iterasi titik tetap) ----------

from roots.openmethod import fixedpoint  # noqa: E402
from roots.utils import relative_error  # noqa: E402


def g_exp(x):
    return np.exp(-x)


FIXEDPOINT_ROOT = 0.5671432904097838


def test_fixedpoint_chapra_example():
    solver = fixedpoint(g_exp, 0, 1e-8)
    root, error = solver.calculate()
    assert abs(root - FIXEDPOINT_ROOT) < 1e-7
    assert error < 1e-8
    assert solver.converged is True
    assert type(root) is float and type(error) is float


def test_fixedpoint_converges_on_last_allowed_iteration():
    ref = fixedpoint(g_exp, 0, 1e-8)
    ref.calculate()
    k = ref.iterations
    solver = fixedpoint(g_exp, 0, 1e-8, max_iterations=k)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = solver.calculate()
    assert solver.converged is True
    assert solver.iterations == k
    assert out == ref._result


def test_fixedpoint_one_iteration_error_definition():
    solver = fixedpoint(g_exp, 0, 1e-8, max_iterations=1)
    with pytest.warns(RuntimeWarning):
        root, error = solver.calculate()
    assert root == 1.0
    assert error == relative_error(1.0, 0.0)
    assert solver.iterations == 1


def test_fixedpoint_error_is_relative_step():
    solver = fixedpoint(g_exp, 0, 1e-4)
    root, error = solver.calculate()
    x_prev = 0.0
    for _ in range(solver.iterations - 1):
        x_prev = float(g_exp(x_prev))
    assert root == float(g_exp(x_prev))
    assert error == relative_error(root, x_prev)


def test_fixedpoint_divergent_warns():
    solver = fixedpoint(lambda x: 2 * x + 1, 1, max_iterations=5)
    with pytest.warns(RuntimeWarning):
        root, error = solver.calculate()
    assert solver.converged is False
    assert solver.iterations == 5
    assert root == 63.0


@pytest.mark.parametrize("g", [lambda x: x**2, lambda x: np.float64(x)**2],
                         ids=["python_float", "numpy"])
def test_fixedpoint_blow_up_raises(g):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ArithmeticError):
            fixedpoint(g, 10).calculate()


@pytest.mark.parametrize("kwargs", [{"epsilon": 0}, {"epsilon": -1}, {"epsilon": "a"},
                                    {"max_iterations": 0}, {"max_iterations": 1.5}])
def test_fixedpoint_value_errors(kwargs):
    with pytest.raises(ValueError):
        fixedpoint(g_exp, 0, **kwargs)


def test_fixedpoint_type_error():
    with pytest.raises(TypeError):
        fixedpoint(2.0, 0)


def test_fixedpoint_reexported():
    import roots
    assert roots.fixedpoint is fixedpoint


def test_fixedpoint_plot():
    import matplotlib.pyplot as plt
    solver = fixedpoint(g_exp, 0, 1e-8)
    fig, ax = solver.plot(show=False)
    assert isinstance(ax, plt.Axes)
    root = solver._result[0]
    marker = [ln for ln in ax.get_lines() if ln.get_label() == 'Akar'][0]
    assert marker.get_xdata()[0] == root
    assert abs(marker.get_ydata()[0]) < 1e-7


# ---------- regresi: I-1, N-2, N-4, N-9 dan celah test ----------

import math  # noqa: E402


def test_secant_converges_on_last_allowed_iteration():
    # I-1: hasil iterasi terakhir yang diizinkan tetap diuji
    ref = secant(cubic, 2, 3, 1e-10)
    ref.calculate()
    k = ref.iterations
    solver = secant(cubic, 2, 3, 1e-10, max_iterations=k)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = solver.calculate()
    assert solver.converged is True
    assert solver.iterations == k
    assert out == ref._result


def test_secant_error_definition():
    solver = secant(cubic, 2, 3, 1e-6)
    root, error = solver.calculate()
    x_0, x_1 = 2.0, 3.0
    for _ in range(solver.iterations):
        x_0, x_1 = x_1, x_1 - cubic(x_1) * (x_0 - x_1) / (cubic(x_0) - cubic(x_1))
    assert root == x_1
    assert error == relative_error(x_1, x_0)


def test_modifiedsecant_returns_exact_new_iterate_and_error():
    # Hasil harus x_new dari iterasi terakhir, dan error = relative_error(x_new, x_sebelumnya)
    solver = modifiedsecant(cubic, 4, epsilon=1e-6)
    root, error = solver.calculate()
    x, delta = 4.0, 0.001
    x_prev = x
    for _ in range(solver.iterations):
        x_prev, x = x, x - cubic(x) * delta / (cubic(x + delta) - cubic(x))
    assert root == x
    assert error == relative_error(x, x_prev)
    assert root != x_prev


def test_newtraph_error_definition():
    solver = newtraph(cubic, 3, dcubic, 1e-6)
    root, error = solver.calculate()
    x = x_prev = 3.0
    for _ in range(solver.iterations):
        x_prev, x = x, x - cubic(x) / dcubic(x)
    assert root == x
    assert error == relative_error(x, x_prev)


@pytest.mark.parametrize("cls", OPEN_CLASSES, ids=OPEN_IDS)
def test_iteration_limit_counts_exactly(cls):
    solver = make_solver(cls, cubic, dcubic, 10.0, epsilon=1e-15, max_iterations=1)
    with pytest.warns(RuntimeWarning, match="Iterasi maksimum"):
        solver.calculate()
    assert solver.iterations == 1


def test_fixedpoint_root_at_zero_converges():
    # N-2: konvergensi linier ke akar di 0 (error relatif tidak pernah turun di bawah 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solver = fixedpoint(lambda x: x / 2, 1, 1e-8)
        root, error = solver.calculate()
    assert solver.converged is True
    assert abs(root) < 1e-8
    assert error < 1e-8
    assert abs(root) <= solver.abs_epsilon


def test_fixedpoint_error_absolute_near_zero():
    # N-2 / F-1: berhenti karena langkah absolut < abs_epsilon -> error = selisih absolut
    solver = fixedpoint(lambda x: x / 2, 1, 1e-3)
    root, error = solver.calculate()
    assert abs(root) <= solver.abs_epsilon
    assert error == abs(root - 2 * root)


def test_fixedpoint_small_nonzero_root_keeps_relative_accuracy():
    # F-1: akar kecil tak nol (1e-10 < epsilon) tidak boleh diterima setelah satu langkah
    solver = fixedpoint(lambda x: (x + 1e-10) / 2, 1e-9)
    root, error = solver.calculate()
    assert solver.converged is True
    assert solver.iterations > 1
    assert abs(root - 1e-10) / 1e-10 < 1e-3
    assert error < 1e-3


def test_fixedpoint_root_at_zero_with_abs_epsilon():
    # F-1: abs_epsilon menentukan kapan akar di 0 diterima
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solver = fixedpoint(lambda x: x / 2, 1, 1e-8, abs_epsilon=1e-6)
        root, error = solver.calculate()
    assert solver.converged is True
    assert abs(root) < 1e-6
    assert error == abs(root - 2 * root) < 1e-6
    assert solver.iterations == 20


@pytest.mark.parametrize("abs_epsilon", ["a", None, 0, -1e-6, math.nan, math.inf])
def test_fixedpoint_invalid_abs_epsilon(abs_epsilon):
    # F-1: abs_epsilon divalidasi seperti di brent
    with pytest.raises(ValueError):
        fixedpoint(g_exp, 0, abs_epsilon=abs_epsilon)


def test_fixedpoint_overflow_raises_arithmetic_error_under_warning_error():
    # N-4: np.exp meluap -> ArithmeticError, bukan RuntimeWarning, juga di bawah -W error
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ArithmeticError):
            fixedpoint(np.exp, 10).calculate()


@pytest.mark.parametrize("x_0", ["a", None, math.inf, -math.inf, math.nan, [1.0, 2.0]])
def test_fixedpoint_invalid_x0(x_0):
    # N-9: x_0 harus bilangan hingga
    with pytest.raises(ValueError):
        fixedpoint(g_exp, x_0)


def test_fixedpoint_plot_widens_range():
    # akar 0.567 di luar [x_0 - 1, x_0 + 1] = [4, 6]
    solver = fixedpoint(g_exp, 5, 1e-8)
    root, _ = solver.calculate()
    _, ax = solver.plot(show=False)
    lo, hi = ax.get_xlim()
    assert lo <= root <= hi
    assert lo < 4

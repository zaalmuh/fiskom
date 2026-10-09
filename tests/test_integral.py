import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

from integral import trapezoid, simpson13, simpson38, romberg, gaussquad


def p(x):
    return 0.2 + 25 * x - 200 * x**2 + 675 * x**3 - 900 * x**4 + 400 * x**5


P_EXACT = 1.6405333333333333


def cube(x):
    return x**3


NC_CLASSES = [trapezoid, simpson13, simpson38]
NC_IDS = ["trapezoid", "simpson13", "simpson38"]


# ---------- Newton-Cotes: akurasi ----------

def test_trapezoid_x2_error_equals_true_error():
    integral, error = trapezoid(lambda x: x**2, 0, 1, 4).calculate()
    assert integral == pytest.approx(0.34375, abs=1e-15)
    assert abs(error - 1 / 96) < 1e-12
    assert type(integral) is float and type(error) is float


@pytest.mark.parametrize("cls, n, expected", [
    (trapezoid, 1, 0.1728),
    (simpson13, 2, 1.367467),
    (simpson13, 4, 1.623467),
    (simpson38, 3, 1.519170),
], ids=["trap1", "simp13_2", "simp13_4", "simp38_3"])
def test_newtoncotes_chapra_polynomial(cls, n, expected):
    integral, _ = cls(p, 0, 0.8, n).calculate()
    assert abs(integral - expected) < 1e-6


@pytest.mark.parametrize("cls, n", [(simpson13, 2), (simpson38, 3), (simpson13, 10), (simpson38, 9)])
def test_simpson_exact_for_cubic(cls, n):
    integral, error = cls(cube, 0, 2, n).calculate()
    assert abs(integral - 4.0) < 1e-12
    assert error < 1e-12


def test_sine_accuracy_and_trapezoid_error_estimate():
    s, _ = simpson13(np.sin, 0, np.pi, 100).calculate()
    assert abs(s - 2) < 1e-7
    t, error = trapezoid(np.sin, 0, np.pi, 100).calculate()
    true_error = abs(t - 2)
    assert true_error < 2e-4
    assert abs(error - true_error) <= 0.1 * true_error


@pytest.mark.parametrize("cls, n, p_order", [(trapezoid, 6, 2), (simpson13, 6, 4), (simpson38, 6, 4)],
                         ids=NC_IDS)
def test_newtoncotes_error_definition(cls, n, p_order):
    I_n, error = cls(np.exp, 0, 1, n).calculate()
    I_2n, _ = cls(np.exp, 0, 1, 2 * n).calculate()
    assert error == pytest.approx(2**p_order / (2**p_order - 1) * abs(I_2n - I_n), rel=1e-12)


@pytest.mark.parametrize("cls, n", [(trapezoid, 10), (simpson13, 10), (simpson38, 9)], ids=NC_IDS)
def test_reversed_limits_negate(cls, n):
    def f(x):
        return np.exp(x) * np.cos(x)
    forward, _ = cls(f, 0, 1, n).calculate()
    backward, _ = cls(f, 1, 0, n).calculate()
    assert backward == pytest.approx(-forward, rel=1e-14)


@pytest.mark.parametrize("cls, n", [(trapezoid, 10), (simpson13, 10), (simpson38, 9)], ids=NC_IDS)
def test_scalar_only_function(cls, n):
    integral, _ = cls(math.sin, 0, math.pi, n).calculate()
    assert abs(integral - 2) < 2e-2


def test_default_n():
    assert trapezoid(cube, 0, 1).n == 100
    assert simpson13(cube, 0, 1).n == 100
    assert simpson38(cube, 0, 1).n == 99


# ---------- Newton-Cotes: validasi ----------

@pytest.mark.parametrize("make", [
    lambda: simpson13(cube, 0, 1, 3),
    lambda: simpson38(cube, 0, 1, 4),
    lambda: trapezoid(cube, 0, 1, 0),
    lambda: trapezoid(cube, 0, 1, 2.5),
    lambda: trapezoid(cube, 0, 1, True),
    lambda: trapezoid(cube, 1, 1, 4),
    lambda: trapezoid(cube, math.inf, 1, 4),
    lambda: simpson13(cube, 0, math.nan, 4),
], ids=["simp13_odd", "simp38_not3", "n0", "n_float", "n_bool", "a_eq_b", "a_inf", "b_nan"])
def test_newtoncotes_value_errors(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize("cls", NC_CLASSES, ids=NC_IDS)
def test_newtoncotes_type_error(cls):
    with pytest.raises(TypeError):
        cls("x", 0, 1, 6)


def test_nonfinite_function_value_raises():
    with np.errstate(divide="ignore"):
        with pytest.raises(ArithmeticError):
            trapezoid(lambda x: 1 / x, 0, 1, 4).calculate()


# ---------- Romberg ----------

def test_romberg_chapra_polynomial():
    solver = romberg(p, 0, 0.8, 1e-8)
    integral, error = solver.calculate()
    assert abs(integral - P_EXACT) < 1e-7
    assert solver.converged is True
    assert solver.iterations == 3
    assert [len(row) for row in solver.table] == [1, 2, 3, 4]
    assert solver.table[0][0] == pytest.approx(0.1728, abs=1e-12)
    assert solver.table[1][1] == pytest.approx(1.367467, abs=1e-6)


def test_romberg_exp():
    integral, error = romberg(np.exp, 0, 1).calculate()
    assert abs(integral - (math.e - 1)) < 1e-10


def test_romberg_error_definition():
    solver = romberg(np.exp, 0, 1, 1e-6)
    integral, error = solver.calculate()
    prev_best = solver.table[-2][-1]
    assert integral == solver.table[-1][-1]
    assert error == abs(integral - prev_best) / abs(integral)


def test_romberg_cubic_error_small():
    solver = romberg(cube, 0, 2)
    integral, error = solver.calculate()
    assert solver.converged is True
    assert abs(integral - 4.0) < 1e-12
    assert error < 1e-12


def test_romberg_max_iterations_warns():
    solver = romberg(np.exp, 0, 1, max_iterations=1)
    with pytest.warns(RuntimeWarning):
        solver.calculate()
    assert solver.converged is False
    assert solver.iterations == 1


def test_romberg_converges_on_last_allowed_iteration():
    ref = romberg(np.exp, 0, 1, 1e-10)
    ref.calculate()
    solver = romberg(np.exp, 0, 1, 1e-10, max_iterations=ref.iterations)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solver.calculate()
    assert solver.converged is True
    assert solver.iterations == ref.iterations


def test_romberg_reversed_limits():
    forward, _ = romberg(np.exp, 0, 1).calculate()
    backward, _ = romberg(np.exp, 1, 0).calculate()
    assert backward == pytest.approx(-forward, rel=1e-12)


@pytest.mark.parametrize("kwargs", [{"epsilon": 0}, {"max_iterations": 0}, {"epsilon": -1e-3},
                                    {"max_iterations": 2.5}])
def test_romberg_value_errors(kwargs):
    with pytest.raises(ValueError):
        romberg(np.exp, 0, 1, **kwargs)


def test_romberg_bad_interval_and_func():
    with pytest.raises(ValueError):
        romberg(np.exp, 1, 1)
    with pytest.raises(TypeError):
        romberg(None, 0, 1)


# ---------- Gauss-Legendre ----------

def test_gaussquad_chapra_polynomial():
    two, _ = gaussquad(p, 0, 0.8, 2).calculate()
    three, _ = gaussquad(p, 0, 0.8, 3).calculate()
    assert abs(two - 1.822578) < 1e-6
    assert abs(three - P_EXACT) < 1e-7


@pytest.mark.parametrize("n", [1, 3, 7])
def test_gaussquad_error_definition(n):
    a, b = 0.2, 1.7
    integral, error = gaussquad(np.exp, a, b, n).calculate()

    def manual(m):
        t, w = np.polynomial.legendre.leggauss(m)
        x = (b + a) / 2 + (b - a) / 2 * t
        return (b - a) / 2 * np.sum(w * np.exp(x))

    assert integral == float(manual(n))
    assert error == float(abs(manual(n + 1) - manual(n)))


def test_gaussquad_high_order_accuracy():
    integral, error = gaussquad(np.exp, 0, 1, 10).calculate()
    assert abs(integral - (math.e - 1)) < 1e-14
    assert error < 1e-13


@pytest.mark.parametrize("n", [0, 2.5, 101, True])
def test_gaussquad_bad_n(n):
    with pytest.raises(ValueError):
        gaussquad(np.exp, 0, 1, n)


def test_gaussquad_bad_interval_and_func():
    with pytest.raises(ValueError):
        gaussquad(np.exp, 2, 2)
    with pytest.raises(TypeError):
        gaussquad(3, 0, 1)


# ---------- plot ----------

@pytest.mark.parametrize("make", [
    lambda: trapezoid(np.sin, 0, np.pi, 8),
    lambda: simpson13(np.sin, 0, np.pi, 8),
    lambda: simpson38(math.sin, 0, math.pi, 9),
    lambda: romberg(p, 0, 0.8),
    lambda: gaussquad(p, 0, 0.8, 4),
], ids=["trapezoid", "simpson13", "simpson38", "romberg", "gaussquad"])
def test_integral_plot(make, monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append(1))
    solver = make()
    fig, ax = solver.plot(show=False)
    assert isinstance(ax, plt.Axes)
    assert fig is ax.figure
    assert calls == []
    assert solver._result is not None


def test_integral_plot_marks_nodes_and_uses_ax():
    _, ax = plt.subplots()
    solver = gaussquad(np.exp, 0, 1, 4)
    fig, ax2 = solver.plot(ax=ax, show=False)
    assert ax2 is ax
    node_lines = [ln for ln in ax.get_lines() if ln.get_label() == 'Node']
    assert len(node_lines) == 1
    assert len(node_lines[0].get_xdata()) == 4


def test_integral_reexports():
    import integral
    for name in ["trapezoid", "simpson13", "simpson38", "romberg", "gaussquad"]:
        assert hasattr(integral, name)


# ---------- regresi: N-1, N-4, N-7, I-6 dan celah test ----------

def test_romberg_no_false_convergence_after_first_row():
    # N-1: T(1) = T(2) = 0 untuk integran ini; jangan berhenti setelah baris pertama
    solver = romberg(lambda x: x * (1 - x) * (x - 0.5)**2, 0, 1)
    integral, error = solver.calculate()
    assert abs(integral - 1 / 120) < 1e-12
    assert solver.converged is True
    assert solver.iterations >= 2


def test_romberg_max_iterations_cap():
    # N-7: max_iterations dibatasi (baris k mengevaluasi 2^(k-1) titik baru)
    assert romberg(np.exp, 0, 1, max_iterations=25).max_iterations == 25
    with pytest.raises(ValueError):
        romberg(np.exp, 0, 1, max_iterations=26)


@pytest.mark.parametrize("make", [
    lambda: trapezoid(lambda x: 1 / x, 0, 1, 4),
    lambda: simpson13(lambda x: 1 / x, 0, 1, 4),
    lambda: simpson38(lambda x: np.log(x), 0, 1, 3),
    lambda: romberg(lambda x: 1 / x, 0, 1),
    lambda: trapezoid(lambda x: np.sqrt(x - 0.5), 0, 1, 4),
], ids=["trap_div0", "simp13_div0", "simp38_log0", "romberg_div0", "trap_invalid"])
def test_nonfinite_integrand_raises_without_warning(make):
    # N-4: ArithmeticError tanpa RuntimeWarning NumPy, juga di bawah -W error
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ArithmeticError):
            make().calculate()


@pytest.mark.parametrize("n", [1, 3, 6])
def test_gaussquad_reversed_limits(n):
    forward, f_err = gaussquad(np.exp, 0.2, 1.7, n).calculate()
    backward, b_err = gaussquad(np.exp, 1.7, 0.2, n).calculate()
    assert backward == pytest.approx(-forward, rel=1e-14)
    assert forward > 0
    assert b_err == pytest.approx(f_err, rel=1e-10, abs=1e-15)


def test_trapezoid_plot_draws_segments():
    _, ax = trapezoid(np.sin, 0, np.pi, 8).plot(show=False)
    segments = [ln for ln in ax.get_lines() if ln.get_label() == 'Segmen']
    assert len(segments) == 1
    np.testing.assert_allclose(segments[0].get_xdata(), np.linspace(0, np.pi, 9))
    _, ax = simpson13(np.sin, 0, np.pi, 8).plot(show=False)
    assert not [ln for ln in ax.get_lines() if ln.get_label() == 'Segmen']


@pytest.mark.parametrize("make", [
    lambda: trapezoid(np.sin, 0, np.pi, 8),
    lambda: romberg(p, 0, 0.8),
    lambda: gaussquad(p, 0, 0.8, 4),
], ids=["trapezoid", "romberg", "gaussquad"])
def test_integral_plot_zero_line_and_shading(make):
    _, ax = make().plot(show=False)
    assert [ln for ln in ax.get_lines() if list(ln.get_ydata()) == [0, 0]]
    assert len(ax.collections) == 1


def test_romberg_plot_marks_finest_level_nodes():
    solver = romberg(p, 0, 0.8, 1e-8)
    _, ax = solver.plot(show=False)
    node = [ln for ln in ax.get_lines() if ln.get_label() == 'Node'][0]
    n_segments = 2 ** solver.iterations
    np.testing.assert_allclose(node.get_xdata(), np.linspace(0, 0.8, n_segments + 1))


def test_gaussquad_plot_marks_gauss_points():
    _, ax = gaussquad(np.exp, 0.2, 1.7, 5).plot(show=False)
    node = [ln for ln in ax.get_lines() if ln.get_label() == 'Node'][0]
    t, _ = np.polynomial.legendre.leggauss(5)
    np.testing.assert_allclose(node.get_xdata(), 0.95 + 0.75 * t, rtol=0, atol=1e-14)


@pytest.mark.parametrize("make, attr, value, fresh", [
    (lambda: trapezoid(cube, 0, 1, 10), "b", 2.0, lambda: trapezoid(cube, 0, 2, 10)),
    (lambda: romberg(cube, 0, 1), "a", -1.0, lambda: romberg(cube, -1, 1)),
    (lambda: gaussquad(cube, 0, 1, 3), "func", lambda x: x, lambda: gaussquad(lambda x: x, 0, 1, 3)),
], ids=["trapezoid", "romberg", "gaussquad"])
def test_integral_plot_recomputes_after_input_change(make, attr, value, fresh):
    # I-6
    solver = make()
    old = solver.calculate()
    setattr(solver, attr, value)
    solver.plot(show=False)
    expected = fresh().calculate()
    assert solver._result == expected
    assert solver._result != old

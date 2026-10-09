import math

import matplotlib.pyplot as plt
import numpy as np
import pytest

from ode import euler, heun, rk4


ODE_CLASSES = [euler, heun, rk4]
ODE_IDS = ["euler", "heun", "rk4"]
ORDERS = {euler: 1, heun: 2, rk4: 4}


def chapra(t, y):
    return 4 * np.exp(0.8 * t) - 0.5 * y


def decay(t, y):
    return -y


def oscillator(t, y):
    return [y[1], -y[0]]


# ---------- akurasi ----------

def test_chapra_example_22_1():
    y_euler, _ = euler(chapra, (0, 4), 2, 1).calculate()
    y_rk4, _ = rk4(chapra, (0, 4), 2, 1).calculate()
    assert abs(y_euler[-1] - 56.84931) < 1e-4
    assert abs(y_rk4[-1] - 75.43917) < 1e-4
    assert y_euler.shape == (5,)


@pytest.mark.parametrize("cls, err_h, ratio_range", [
    (euler, 1.92e-2, (1.8, 2.2)),
    (heun, 6.6e-4, (3.6, 4.4)),
    (rk4, 3.3e-7, (14, 18)),
], ids=ODE_IDS)
def test_convergence_order(cls, err_h, ratio_range):
    exact = math.exp(-1)
    y_h, _ = cls(decay, (0, 1), 1, 0.1).calculate()
    y_h2, _ = cls(decay, (0, 1), 1, 0.05).calculate()
    e1, e2 = abs(y_h[-1] - exact), abs(y_h2[-1] - exact)
    assert e1 == pytest.approx(err_h, rel=0.05)
    assert ratio_range[0] <= e1 / e2 <= ratio_range[1]


@pytest.mark.parametrize("cls", ODE_CLASSES, ids=ODE_IDS)
def test_error_estimate_close_to_true_error(cls):
    y, error = cls(decay, (0, 1), 1, 0.1).calculate()
    true_error = abs(y[-1] - math.exp(-1))
    assert abs(error - true_error) <= 0.1 * true_error
    assert type(error) is float


@pytest.mark.parametrize("cls", ODE_CLASSES, ids=ODE_IDS)
def test_error_definition(cls):
    _, error = cls(oscillator, (0, 1.5), [1, 0], 0.1).calculate()
    y_h, _ = cls(oscillator, (0, 1.5), [1, 0], 0.1).calculate()
    y_h2, _ = cls(oscillator, (0, 1.5), [1, 0], 0.05).calculate()
    p = ORDERS[cls]
    expected = 2**p / (2**p - 1) * np.max(np.abs(y_h[-1] - y_h2[-1]))
    assert error == pytest.approx(expected, rel=1e-12)


def test_rk4_harmonic_oscillator_system():
    solver = rk4(oscillator, (0, 2 * np.pi), [1, 0], 0.01)
    y, _ = solver.calculate()
    n = math.ceil(2 * np.pi / 0.01)
    assert y.shape == (n + 1, 2)
    assert solver.t.shape == (n + 1,)
    assert solver.t[-1] == 2 * np.pi
    assert np.max(np.abs(y[-1] - [1, 0])) < 1e-8
    assert y.dtype == np.float64


def test_uneven_last_step():
    solver = rk4(decay, (0, 1), 1, 0.3)
    y, _ = solver.calculate()
    # 3 * 0.3 = 0.8999999999999999 dalam float64, sehingga dibandingkan dengan toleransi
    np.testing.assert_allclose(solver.t, [0, 0.3, 0.6, 0.9, 1.0], rtol=0, atol=1e-15)
    assert solver.t[-1] == 1.0
    assert abs(y[-1] - math.exp(-1)) < 1e-4


def test_grid_tolerance_avoids_tiny_last_step():
    solver = euler(decay, (0, 1), 1, 0.1)
    solver.calculate()
    assert len(solver.t) == 11


def test_list_y0_of_length_one_gives_2d():
    y, _ = euler(decay, (0, 1), [1.0], 0.5).calculate()
    assert y.shape == (3, 1)


# ---------- validasi ----------

@pytest.mark.parametrize("args", [
    (decay, (0, 1), 1, 0),
    (decay, (0, 1), 1, -0.1),
    (decay, (0, 1), 1, math.inf),
    (decay, (1, 1), 1, 0.1),
    (decay, (1, 0), 1, 0.1),
    (decay, (0, math.nan), 1, 0.1),
    (decay, (0,), 1, 0.1),
    (lambda t, y: [1.0, 2.0], (0, 1), 1, 0.1),
    (decay, (0, 1), math.nan, 0.1),
    (decay, (0, 1), [1.0, math.nan], 0.1),
    (decay, (0, 1), [], 0.1),
], ids=["h0", "h_neg", "h_inf", "tf_eq_t0", "tf_lt_t0", "tf_nan", "tspan_len1", "bad_len",
        "y0_nan", "y0_nan_sys", "y0_empty"])
@pytest.mark.parametrize("cls", ODE_CLASSES, ids=ODE_IDS)
def test_value_errors(cls, args):
    with pytest.raises(ValueError):
        cls(*args)


@pytest.mark.parametrize("cls", ODE_CLASSES, ids=ODE_IDS)
def test_type_error(cls):
    with pytest.raises(TypeError):
        cls("dydt", (0, 1), 1, 0.1)


@pytest.mark.parametrize("cls", ODE_CLASSES, ids=ODE_IDS)
def test_blow_up_raises(cls):
    with pytest.raises(ArithmeticError):
        cls(lambda t, y: y**2, (0, 2), 1, 0.1).calculate()


# ---------- plot ----------

@pytest.mark.parametrize("cls", ODE_CLASSES, ids=ODE_IDS)
def test_plot_one_line_per_component(cls, monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append(1))
    solver = cls(oscillator, (0, 1), [1, 0], 0.1)
    fig, ax = solver.plot(show=False)
    assert isinstance(ax, plt.Axes)
    assert calls == []
    assert [ln.get_label() for ln in ax.get_lines()] == ["y[0]", "y[1]"]
    assert ax.get_lines()[0].get_marker() == 'o'


def test_plot_scalar_no_markers_for_many_steps():
    _, ax = rk4(decay, (0, 1), 1, 0.01).plot(show=False)
    lines = ax.get_lines()
    assert len(lines) == 1
    assert lines[0].get_marker() in (None, 'None', '')


def test_ode_reexports():
    import ode
    for name in ["euler", "heun", "rk4"]:
        assert hasattr(ode, name)


# ---------- regresi: N-3, I-6 dan celah test ----------

def test_grid_tolerance_triggered():
    # 2.1 / 0.3 = 7.000000000000001 dalam float64: tanpa toleransi ada langkah ke-8 yang sangat kecil
    assert 2.1 / 0.3 > 7
    solver = euler(decay, (0, 2.1), 1, 0.3)
    solver.calculate()
    assert len(solver.t) == 8
    assert solver.t[-1] == 2.1


@pytest.mark.parametrize("cls", ODE_CLASSES, ids=ODE_IDS)
def test_dydt_in_place_change_does_not_corrupt_solution(cls):
    # N-3: dydt yang mengubah y di tempat tidak boleh merusak solusi yang disimpan
    def mutating(t, y):
        out = -y.copy()
        y[0] = 99.0
        return out

    y_mut, _ = cls(mutating, (0, 1), 1, 0.1).calculate()
    y_ref, _ = cls(decay, (0, 1), 1, 0.1).calculate()
    assert y_mut[0] == 1.0
    np.testing.assert_array_equal(y_mut, y_ref)


def test_ode_plot_recomputes_after_input_change():
    # I-6
    solver = euler(decay, (0, 1), 1, 0.1)
    solver.calculate()
    solver.h = 0.25
    _, ax = solver.plot(show=False)
    assert len(ax.get_lines()[0].get_xdata()) == 5
    assert len(solver.t) == 5

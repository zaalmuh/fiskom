import math

import matplotlib.pyplot as plt
import numpy as np
import pytest

from cases import cubic, dcubic
from roots.bracketmethod import bisection, falseposition
from roots.openmethod import newtraph, secant, modifiedsecant, brent
from roots.utils import plot_result

SOLVERS = {
    "bisection": lambda: bisection(cubic, 2, 4, 1e-5),
    "falseposition": lambda: falseposition(cubic, 2, 4, 1e-5),
    "newtraph": lambda: newtraph(cubic, 3, dcubic, 1e-5),
    "secant": lambda: secant(cubic, 2, 3, 1e-5),
    "modifiedsecant": lambda: modifiedsecant(cubic, 4),
    "brent": lambda: brent(cubic, 2, 4),
}


@pytest.mark.parametrize("name", list(SOLVERS))
def test_plot_runs_default(name):
    # Pemanggilan seperti di notebook: plot() tanpa argumen (plt.show di-monkeypatch)
    SOLVERS[name]().plot()


@pytest.mark.parametrize("name", list(SOLVERS))
def test_plot_returns_fig_ax_with_root_marker(name):
    solver = SOLVERS[name]()
    root, error = solver.calculate()
    fig, ax = solver.plot(show=False)
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)
    marker = [line for line in ax.get_lines() if line.get_label() == "Akar"][0]
    assert marker.get_xdata()[0] == root
    lo, hi = ax.get_xlim()
    assert lo <= root <= hi


def test_plot_reuses_cached_result():
    solver = bisection(cubic, 2, 4, 1e-5)
    solver.calculate()
    calls = []
    solver.calculate = lambda: calls.append(1)
    solver.plot(show=False)
    assert calls == []


def test_plot_on_given_axes():
    fig, ax = plt.subplots()
    fig2, ax2 = bisection(cubic, 2, 4).plot(ax=ax, show=False)
    assert ax2 is ax and fig2 is fig


def test_plot_widens_range_to_include_root():
    # Newton dari x_0 = 10 konvergen jauh di luar [x_0 - 1, x_0 + 1]
    solver = newtraph(cubic, 10, dcubic, 1e-8)
    root, error = solver.calculate()
    fig, ax = solver.plot(show=False)
    lo, hi = ax.get_xlim()
    assert lo <= root <= hi


def test_plot_scalar_only_function():
    f = lambda x: math.cos(x) - x  # noqa: E731
    fig, ax = bisection(f, 0, 1).plot(show=False)
    assert isinstance(ax, plt.Axes)


def test_plot_result_constant_function():
    x = np.linspace(0, 1, 10)
    y = np.full_like(x, 3.0)
    fig, ax = plot_result(x, y, 0.5, lambda x: 3.0, show=False)
    lo, hi = ax.get_ylim()
    assert lo < hi


# ---------- regresi: I-6 dan celah test plot ----------

from roots.openmethod import fixedpoint  # noqa: E402

ALL_SOLVERS = dict(SOLVERS, fixedpoint=lambda: fixedpoint(lambda x: np.exp(-x), 0, 1e-8))


def test_plot_result_zero_function_guard():
    # y semuanya 0 -> rentang y nol, harus dilebarkan menjadi [-1, 1]
    x = np.linspace(0, 1, 10)
    fig, ax = plot_result(x, np.zeros_like(x), 0.5, lambda x: 0.0, show=False)
    assert ax.get_ylim() == (-1.0, 1.0)


@pytest.mark.parametrize("name", list(ALL_SOLVERS))
def test_plot_draws_zero_line(name):
    _, ax = ALL_SOLVERS[name]().plot(show=False)
    zero_lines = [ln for ln in ax.get_lines() if list(ln.get_ydata()) == [0, 0]]
    assert len(zero_lines) == 1


@pytest.mark.parametrize("name", list(ALL_SOLVERS))
@pytest.mark.parametrize("show", [False, True])
def test_plot_show_flag(name, show, monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append(1))
    ALL_SOLVERS[name]().plot(show=show)
    assert calls == ([1] if show else [])


@pytest.mark.parametrize("name", list(ALL_SOLVERS))
def test_plot_reuses_cached_result_all(name):
    solver = ALL_SOLVERS[name]()
    solver.calculate()
    calls = []
    solver.calculate = lambda: calls.append(1)
    solver.plot(show=False)
    assert calls == []


def test_plot_recomputes_after_interval_change():
    # I-6: plot() tidak boleh memakai hasil lama setelah a, b diubah
    solver = bisection(np.sin, 3, 4, 1e-10)
    solver.calculate()
    solver.a, solver.b = 6, 7
    _, ax = solver.plot(show=False)
    marker = [ln for ln in ax.get_lines() if ln.get_label() == "Akar"][0]
    assert abs(marker.get_xdata()[0] - 2 * np.pi) < 1e-8
    assert abs(solver._result[0] - 2 * np.pi) < 1e-8


@pytest.mark.parametrize("make, attr, value", [
    (lambda: newtraph(cubic, 3, dcubic, 1e-5), "epsilon", 1e-12),
    (lambda: secant(cubic, 2, 3, 1e-5), "x_0", 2.5),
    (lambda: modifiedsecant(cubic, 4), "delta", 1e-6),
    (lambda: brent(cubic, 2, 4), "abs_epsilon", 1e-12),
    (lambda: falseposition(cubic, 2, 4, 1e-5), "func", lambda x: x - 3),
    (lambda: fixedpoint(lambda x: np.exp(-x), 0, 1e-3), "max_iterations", 2),
], ids=["newtraph", "secant", "modifiedsecant", "brent", "falseposition", "fixedpoint"])
def test_plot_recomputes_after_any_input_change(make, attr, value):
    import warnings
    solver = make()
    solver.calculate()
    setattr(solver, attr, value)
    calls = []
    original = solver.calculate

    def spy():
        calls.append(1)
        return original()
    solver.calculate = spy
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver.plot(show=False)
    assert calls == [1]

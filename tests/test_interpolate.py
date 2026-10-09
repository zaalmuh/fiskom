import matplotlib.pyplot as plt
import numpy as np
import pytest

from interpolate import newtint, lagrange


CLASSES = [newtint, lagrange]
IDS = ["newtint", "lagrange"]


# ---------- akurasi ----------

@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_chapra_ln_quadratic(cls):
    x = [1, 4, 6]
    value, _ = cls(x, np.log(x), 2).calculate()
    assert abs(value - 0.5658444) < 1e-6
    assert type(value) is float


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_chapra_ln_cubic_with_error(cls):
    x = [1, 4, 6, 5]
    value, error = cls(x, np.log(x), 2).calculate()
    assert abs(value - 0.6287686) < 1e-6
    assert abs(error - 0.0629242) < 1e-6
    assert type(error) is float


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_error_definition(cls):
    x = np.array([0.5, 1.7, 3.1, 2.2, 4.0])
    y = np.sin(x)
    xq = np.array([0.9, 2.5, 3.6])
    value, error = cls(x, y, xq).calculate()
    lower, _ = cls(x[:-1], y[:-1], xq).calculate()
    np.testing.assert_allclose(error, np.abs(value - lower), rtol=1e-10, atol=1e-14)


def test_newtint_error_is_last_term():
    x = np.array([1.0, 4.0, 6.0, 5.0])
    solver = newtint(x, np.log(x), 2.0)
    _, error = solver.calculate()
    b = solver.coefficients
    assert error == abs(b[-1] * (2 - 1) * (2 - 4) * (2 - 6))
    assert b[0] == np.log(1.0)


def test_lagrange_newtint_agree_random():
    rng = np.random.default_rng(12345)
    x = rng.permutation(np.linspace(-2, 3, 6)) + rng.uniform(-0.1, 0.1, 6)
    y = rng.normal(size=6)
    xq = rng.uniform(-2, 3, 20)
    v1, e1 = newtint(x, y, xq).calculate()
    v2, e2 = lagrange(x, y, xq).calculate()
    np.testing.assert_allclose(v1, v2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(e1, e2, rtol=0, atol=1e-10)


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_passes_through_data(cls):
    x = np.array([0.0, 1.0, 2.5, 3.0, 4.2])
    y = np.cos(x) + x
    value, _ = cls(x, y, x).calculate()
    assert np.max(np.abs(value - y)) < 1e-12


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_cubic_exact(cls):
    def f(t):
        return 2 * t**3 - t**2 + 0.5 * t - 3
    xq = np.array([-0.7, 0.3, 1.9, 2.4])
    x4 = np.array([-1.0, 0.0, 1.0, 2.0])
    value, _ = cls(x4, f(x4), xq).calculate()
    assert np.max(np.abs(value - f(xq))) < 1e-10
    x5 = np.array([-1.0, 0.0, 1.0, 2.0, 3.0])
    value, error = cls(x5, f(x5), xq).calculate()
    assert np.max(np.abs(value - f(xq))) < 1e-10
    assert np.max(error) < 1e-10


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
@pytest.mark.parametrize("shape", [(5,), (2, 3)])
def test_array_query_shape(cls, shape):
    x = [0, 1, 2, 3]
    xq = np.linspace(0, 3, int(np.prod(shape))).reshape(shape)
    value, error = cls(x, [1, 2, 0, 5], xq).calculate()
    assert isinstance(value, np.ndarray) and value.shape == shape
    assert isinstance(error, np.ndarray) and error.shape == shape
    assert value.dtype == np.float64


def test_two_points_is_linear():
    value, error = newtint([0, 2], [1, 5], 0.5).calculate()
    assert value == pytest.approx(2.0)
    assert error == pytest.approx(abs(2 * 0.5))


# ---------- validasi ----------

@pytest.mark.parametrize("x, y, xq", [
    ([1, 2, 2], [1, 2, 3], 1.5),
    ([1, 2, 3], [1, 2], 1.5),
    ([1], [1], 1.5),
    ([1, np.nan, 3], [1, 2, 3], 1.5),
    ([1, 2, 3], [1, np.inf, 3], 1.5),
    ([[1, 2], [3, 4]], [[1, 2], [3, 4]], 1.5),
    ([1, 2, 3], [1, 2, 3], np.nan),
    ([1, 2, 3], [1, 2, 3], [1.0, np.inf]),
], ids=["dup_x", "unequal", "single", "nan_x", "inf_y", "2d", "xq_nan", "xq_inf"])
@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_value_errors(cls, x, y, xq):
    with pytest.raises(ValueError):
        cls(x, y, xq)


# ---------- plot ----------

@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
@pytest.mark.parametrize("xq", [2.0, [0.5, 7.0]], ids=["scalar", "array"])
def test_plot(cls, xq, monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append(1))
    x = [1, 4, 6, 5]
    solver = cls(x, np.log(x), xq)
    fig, ax = solver.plot(show=False)
    assert isinstance(ax, plt.Axes)
    assert calls == []
    query = [ln for ln in ax.get_lines() if ln.get_label() == 'Query'][0]
    np.testing.assert_allclose(query.get_xdata(), np.atleast_1d(xq))
    poly = [ln for ln in ax.get_lines() if ln.get_label() == 'Polinom'][0]
    assert min(poly.get_xdata()) <= min(np.min(x), np.min(xq))
    assert max(poly.get_xdata()) >= max(np.max(x), np.max(xq))


def test_interpolate_reexports():
    import interpolate
    for name in ["newtint", "lagrange"]:
        assert hasattr(interpolate, name)


# ---------- regresi: N-8, I-6 dan celah test ----------

@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
@pytest.mark.parametrize("xq", [[], np.array([]), np.empty((0, 3))], ids=["list", "array", "2d"])
def test_empty_query_rejected(cls, xq):
    # N-8: xq kosong ditolak saat validasi (calculate() dan plot() konsisten)
    with pytest.raises(ValueError):
        cls([1, 2, 3], [1, 4, 9], xq)


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_plot_polynomial_sample_count(cls):
    _, ax = cls([1, 4, 6, 5], np.log([1, 4, 6, 5]), 2.0).plot(show=False)
    poly = [ln for ln in ax.get_lines() if ln.get_label() == 'Polinom'][0]
    assert len(poly.get_xdata()) == 200


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_plot_recomputes_after_query_change(cls):
    # I-6
    x = np.array([1.0, 4.0, 6.0, 5.0])
    solver = cls(x, np.log(x), 2.0)
    solver.calculate()
    solver.xq = np.array(3.0)
    _, ax = solver.plot(show=False)
    query = [ln for ln in ax.get_lines() if ln.get_label() == 'Query'][0]
    assert query.get_ydata()[0] == pytest.approx(cls(x, np.log(x), 3.0).calculate()[0])


def test_newtint_recomputes_coefficients_after_data_change():
    solver = newtint([0.0, 1.0, 2.0], [0.0, 1.0, 4.0], 1.5)
    solver.calculate()
    solver.y = np.array([0.0, 1.0, 8.0])
    value, _ = solver.calculate()
    assert value == pytest.approx(lagrange([0.0, 1.0, 2.0], [0.0, 1.0, 8.0], 1.5).calculate()[0])

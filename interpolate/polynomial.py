import numpy as np

from roots.utils import start_calculation, cached_result
from interpolate.utils import validate_data, validate_query, to_output, plot_interpolation


def _divided_differences(x, y):
    """Koefisien Newton b_0 ... b_(n-1) dari tabel beda terbagi."""
    n = x.size
    b = y.copy()
    for j in range(1, n):
        b[j:] = (b[j:] - b[j - 1:-1]) / (x[j:] - x[:n - j])
    return b


def _newton_eval(b, x, xq):
    """Evaluasi polinom Newton (skema Horner) pada xq."""
    result = np.full_like(xq, b[-1], dtype=float)
    for k in range(b.size - 2, -1, -1):
        result = result * (xq - x[k]) + b[k]
    return result


def _lagrange_eval(x, y, xq):
    """Evaluasi polinom Lagrange melalui titik (x, y) pada xq."""
    result = np.zeros_like(xq, dtype=float)
    for i in range(x.size):
        L = np.ones_like(xq, dtype=float)
        for j in range(x.size):
            if j != i:
                L = L * (xq - x[j]) / (x[i] - x[j])
        result = result + y[i] * L
    return result


class newtint:
    """
    Kelas untuk interpolasi polinom Newton (beda terbagi)
    Attributes:
        x, y            : data (minimal 2 titik, x berbeda semua, urutan bebas)
        xq              : titik query (skalar atau array tidak kosong)
        coefficients    : koefisien b_0 ... b_(n-1) dari beda terbagi (dihitung ulang oleh calculate())
    calculate() -> (value, error)
        value = p_(n-1)(xq)
        error = |p_(n-1)(xq) - p_(n-2)(xq)| = |b_(n-1) * prod_(i < n-1) (xq - x_i)|
                (estimasi error Chapra untuk polinom orde lebih rendah)
        value dan error berupa float untuk xq skalar, atau array dengan bentuk yang sama dengan xq
    """
    _inputs = ('x', 'y', 'xq')

    def __init__(self, x, y, xq):
        self.x, self.y = validate_data(x, y)
        self.xq = validate_query(xq)
        self.coefficients = _divided_differences(self.x, self.y)
        self._result = None

    def _poly(self, xq):
        return _newton_eval(self.coefficients, self.x, np.asarray(xq, dtype=float))

    def calculate(self):
        """
        Menghitung nilai polinom interpolasi Newton di xq
        Returns:
            (value, error)
        """
        start_calculation(self)
        self.coefficients = _divided_differences(self.x, self.y)
        x, b, xq = self.x, self.coefficients, self.xq
        value = self._poly(xq)
        last_term = np.full_like(xq, b[-1], dtype=float)
        for i in range(x.size - 1):
            last_term = last_term * (xq - x[i])
        self._result = (to_output(value), to_output(np.abs(last_term)))
        return self._result

    def plot(self, ax=None, show=True):
        """
        Plot data, polinom interpolasi, dan titik query.
        Hasil calculate() dipakai ulang, kecuali input diubah setelah calculate().
        Returns:
            (fig, ax)
        """
        value, error = cached_result(self)
        return plot_interpolation(self._poly, self.x, self.y, self.xq, value, ax=ax, show=show,
                                  title='Interpolasi polinom Newton')


class lagrange:
    """
    Kelas untuk interpolasi polinom Lagrange
    Attributes:
        x, y    : data (minimal 2 titik, x berbeda semua, urutan bebas)
        xq      : titik query (skalar atau array tidak kosong)
    calculate() -> (value, error)
        value = p_(n-1)(xq)
        error = |p_(n-1)(xq) - p_(n-2)(xq)|, dengan p_(n-2) polinom Lagrange tanpa titik data terakhir
                (definisi sama dengan newtint)
        value dan error berupa float untuk xq skalar, atau array dengan bentuk yang sama dengan xq
    """
    _inputs = ('x', 'y', 'xq')

    def __init__(self, x, y, xq):
        self.x, self.y = validate_data(x, y)
        self.xq = validate_query(xq)
        self._result = None

    def _poly(self, xq):
        return _lagrange_eval(self.x, self.y, np.asarray(xq, dtype=float))

    def calculate(self):
        """
        Menghitung nilai polinom interpolasi Lagrange di xq
        Returns:
            (value, error)
        """
        start_calculation(self)
        value = self._poly(self.xq)
        lower = _lagrange_eval(self.x[:-1], self.y[:-1], self.xq)
        self._result = (to_output(value), to_output(np.abs(value - lower)))
        return self._result

    def plot(self, ax=None, show=True):
        """
        Plot data, polinom interpolasi, dan titik query.
        Hasil calculate() dipakai ulang, kecuali input diubah setelah calculate().
        Returns:
            (fig, ax)
        """
        value, error = cached_result(self)
        return plot_interpolation(self._poly, self.x, self.y, self.xq, value, ax=ax, show=show,
                                  title='Interpolasi polinom Lagrange')

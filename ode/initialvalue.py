import numpy as np
import matplotlib.pyplot as plt

from roots.utils import start_calculation, cached_result
from ode.utils import validate_ivp, integrate


def _euler_step(f, t, y, h):
    return y + h * f(t, y)


def _heun_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h, y + h * k1)
    return y + h / 2 * (k1 + k2)


def _rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h / 2, y + h / 2 * k1)
    k3 = f(t + h / 2, y + h / 2 * k2)
    k4 = f(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


class _initialvalue:
    """Kelas dasar untuk solver masalah nilai awal satu langkah (dipakai euler, heun, rk4)."""
    _step = None
    _order = None
    _name = ''
    _inputs = ('dydt', 'tspan', 'y0', 'h')

    def __init__(self, dydt, tspan, y0, h):
        t0, tf, y0_arr = validate_ivp(dydt, tspan, y0, h)
        self.dydt = dydt
        self.tspan = (t0, tf)
        self.y0 = y0_arr
        self.h = float(h)
        self._scalar = np.ndim(y0) == 0
        self.t = None
        self._result = None

    def _solve(self, h):
        t0, tf = self.tspan
        return integrate(type(self)._step, self.dydt, t0, tf, self.y0, h, self._name)

    def calculate(self):
        """
        Menyelesaikan masalah nilai awal
        Returns:
            (y, error) : y berbentuk (n+1,) untuk y0 skalar atau (n+1, m) untuk sistem;
                         error = estimasi Richardson (step doubling) di tf:
                         2^p/(2^p - 1) * max|y_h(tf) - y_(h/2)(tf)|
            Grid waktu disimpan di self.t (bentuk (n+1,)).
        Raises:
            ArithmeticError : jika solusi menjadi tak hingga / NaN
        """
        start_calculation(self)
        p = self._order
        t, Y = self._solve(self.h)
        _, Y_half = self._solve(self.h / 2)
        error = 2 ** p / (2 ** p - 1) * np.max(np.abs(Y[-1] - Y_half[-1]))
        self.t = t
        y = Y[:, 0].copy() if self._scalar else Y
        self._result = (y, float(error))
        return self._result

    def plot(self, ax=None, show=True):
        """
        Plot tiap komponen solusi terhadap t (dengan marker bila jumlah langkah <= 50).
        Hasil calculate() dipakai ulang, kecuali input diubah setelah calculate().
        Returns:
            (fig, ax)
        """
        y, error = cached_result(self)
        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure
        Y = y.reshape(len(self.t), -1)
        marker = 'o' if len(self.t) - 1 <= 50 else None
        for j in range(Y.shape[1]):
            ax.plot(self.t, Y[:, j], marker=marker, markersize=3, label=f'y[{j}]')
        ax.set_title(f'Solusi ODE ({self._name}, h = {self.h:g})')
        ax.set_xlabel('t')
        ax.set_ylabel('y')
        ax.legend()
        ax.grid()
        if show:
            plt.show()
        return fig, ax


class euler(_initialvalue):
    """
    Kelas untuk menyelesaikan ODE dy/dt = f(t, y) dengan metode Euler
    y_(i+1) = y_i + h f(t_i, y_i)
    Attributes:
        dydt    : fungsi dydt(t, y); y berupa array 1-D (panjang 1 untuk ODE tunggal), jadi
                  pakai np.sin(y) atau y[0], bukan math.sin(y); y adalah salinan dan boleh diubah
        tspan   : (t0, tf) dengan tf > t0
        y0      : nilai awal (skalar atau array untuk sistem ODE)
        h       : ukuran langkah (langkah terakhir diperpendek agar berakhir tepat di tf)
        t       : grid waktu (diisi oleh calculate())
    calculate() -> (y, error)
        error = 2/1 * max|y_h(tf) - y_(h/2)(tf)|   (estimasi Richardson, p = 1)
    """
    _step = staticmethod(_euler_step)
    _order = 1
    _name = 'Euler'


class heun(_initialvalue):
    """
    Kelas untuk menyelesaikan ODE dy/dt = f(t, y) dengan metode Heun (tanpa iterasi korektor)
    k1 = f(t_i, y_i), k2 = f(t_i + h, y_i + h k1), y_(i+1) = y_i + h (k1 + k2)/2
    Attributes:
        dydt, tspan, y0, h, t : sama seperti euler
    calculate() -> (y, error)
        error = 4/3 * max|y_h(tf) - y_(h/2)(tf)|   (estimasi Richardson, p = 2)
    """
    _step = staticmethod(_heun_step)
    _order = 2
    _name = 'Heun'


class rk4(_initialvalue):
    """
    Kelas untuk menyelesaikan ODE dy/dt = f(t, y) dengan metode Runge-Kutta orde 4 klasik
    y_(i+1) = y_i + h (k1 + 2 k2 + 2 k3 + k4)/6
    Attributes:
        dydt, tspan, y0, h, t : sama seperti euler
    calculate() -> (y, error)
        error = 16/15 * max|y_h(tf) - y_(h/2)(tf)|   (estimasi Richardson, p = 4)
    """
    _step = staticmethod(_rk4_step)
    _order = 4
    _name = 'RK4'

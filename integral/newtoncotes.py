import numpy as np

from roots.utils import start_calculation, cached_result
from integral.utils import validate_integral, function_values, plot_integral


def _trapezoid_rule(func, a, b, n):
    x = np.linspace(a, b, n + 1)
    y = function_values(func, x)
    h = (b - a) / n
    return h * (y[0] / 2 + np.sum(y[1:-1]) + y[-1] / 2)


def _simpson13_rule(func, a, b, n):
    x = np.linspace(a, b, n + 1)
    y = function_values(func, x)
    h = (b - a) / n
    return h / 3 * (y[0] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-1:2]) + y[-1])


def _simpson38_rule(func, a, b, n):
    x = np.linspace(a, b, n + 1)
    y = function_values(func, x)
    h = (b - a) / n
    inner = y[1:-1]
    idx = np.arange(1, n)
    weights = np.where(idx % 3 == 0, 2.0, 3.0)
    return 3 * h / 8 * (y[0] + np.sum(weights * inner) + y[-1])


class _newtoncotes:
    """Kelas dasar untuk aturan Newton-Cotes komposit (dipakai trapezoid, simpson13, simpson38)."""
    _rule = None
    _order = None
    _multiple_of = 1
    _name = ''
    _inputs = ('func', 'a', 'b', 'n')

    def __init__(self, func, a, b, n):
        validate_integral(func, a, b, n, self._multiple_of)
        self.func = func
        self.a = float(a)
        self.b = float(b)
        self.n = int(n)
        self._result = None

    def calculate(self):
        start_calculation(self)
        rule = type(self)._rule
        p = self._order
        I_n = float(rule(self.func, self.a, self.b, self.n))
        I_2n = float(rule(self.func, self.a, self.b, 2 * self.n))
        error = 2 ** p / (2 ** p - 1) * abs(I_2n - I_n)
        self._result = (I_n, float(error))
        return self._result

    def plot(self, ax=None, show=True):
        """
        Plot f(x) pada [a, b], luas yang diarsir, dan n + 1 node.
        Hasil calculate() dipakai ulang, kecuali input diubah setelah calculate().
        Returns:
            (fig, ax)
        """
        result, error = cached_result(self)
        nodes = np.linspace(self.a, self.b, self.n + 1)
        return plot_integral(self.func, self.a, self.b, nodes, ax=ax, show=show,
                             title=f'{self._name}: I = {result:.6g}',
                             segments=isinstance(self, trapezoid))


class trapezoid(_newtoncotes):
    """
    Kelas untuk menghitung integral f(x) pada [a, b] dengan aturan trapesium komposit
    I = h [f_0/2 + f_1 + ... + f_(n-1) + f_n/2], h = (b - a)/n
    Attributes:
        func    : fungsi yang diintegralkan
        a, b    : batas integrasi (a > b menghasilkan integral negatif)
        n       : jumlah segmen (bilangan bulat >= 1)
    calculate() -> (integral, error)
        error = estimasi Richardson untuk error hasil n segmen:
                4/3 * |I_2n - I_n|   (p = 2)
    """
    _rule = staticmethod(_trapezoid_rule)
    _order = 2
    _multiple_of = 1
    _name = 'Trapesium'

    def __init__(self, func, a, b, n=100):
        super().__init__(func, a, b, n)


class simpson13(_newtoncotes):
    """
    Kelas untuk menghitung integral f(x) pada [a, b] dengan aturan Simpson 1/3 komposit
    Attributes:
        func    : fungsi yang diintegralkan
        a, b    : batas integrasi (a > b menghasilkan integral negatif)
        n       : jumlah segmen (bilangan bulat genap >= 2)
    calculate() -> (integral, error)
        error = estimasi Richardson untuk error hasil n segmen:
                16/15 * |I_2n - I_n|   (p = 4)
    """
    _rule = staticmethod(_simpson13_rule)
    _order = 4
    _multiple_of = 2
    _name = 'Simpson 1/3'

    def __init__(self, func, a, b, n=100):
        super().__init__(func, a, b, n)


class simpson38(_newtoncotes):
    """
    Kelas untuk menghitung integral f(x) pada [a, b] dengan aturan Simpson 3/8 komposit
    Attributes:
        func    : fungsi yang diintegralkan
        a, b    : batas integrasi (a > b menghasilkan integral negatif)
        n       : jumlah segmen (bilangan bulat kelipatan 3, >= 3)
    calculate() -> (integral, error)
        error = estimasi Richardson untuk error hasil n segmen:
                16/15 * |I_2n - I_n|   (p = 4)
    """
    _rule = staticmethod(_simpson38_rule)
    _order = 4
    _multiple_of = 3
    _name = 'Simpson 3/8'

    def __init__(self, func, a, b, n=99):
        super().__init__(func, a, b, n)

import numpy as np
from roots.utils import (plot_result, validate_common, check_bracket, warn_max_iterations,
                         evaluate, plot_range, check_function_value, start_calculation,
                         cached_result)


class bisection:
    """
    Kelas untuk mencari akar dari fungsi f menggunakan metode bisection
    Attributes:
        func            : fungsi yang akan dicari akarnya
        a               : batas bawah interval
        b               : batas atas interval
        epsilon         : toleransi kesalahan (pada |f(x)|)
        max_iterations  : jumlah iterasi maksimum
        iterations      : jumlah iterasi yang dilakukan (diisi oleh calculate())
        converged       : True jika toleransi tercapai (diisi oleh calculate())
    """
    _inputs = ('func', 'a', 'b', 'epsilon', 'max_iterations')

    def __init__(self, func, a, b, epsilon=0.001, max_iterations=1000):
        validate_common(func, epsilon, max_iterations)
        self.func = func
        self.a = float(a)
        self.b = float(b)
        self.epsilon = float(epsilon)
        self.max_iterations = int(max_iterations)
        self.iterations = 0
        self.converged = False
        self._result = None

    def calculate(self):
        """
        Menghitung akar dari fungsi func menggunakan metode bisection
        Returns:
            (root, error) : akar dalam interval [a, b] dan error = residual |f(root)|
        Raises:
            ValueError      : jika a atau b tidak hingga, a == b, atau f(a) dan f(b) bertanda sama
            ArithmeticError : jika f bernilai tak hingga / NaN di dalam bracket
        """
        a, b = self.a, self.b
        func = self.func
        epsilon = self.epsilon
        max_iterations = self.max_iterations
        self.iterations, self.converged = 0, False
        start_calculation(self)

        endpoint = check_bracket(func, a, b)
        if endpoint is not None:
            self.converged = True
            self._result = (float(endpoint), 0.0)
            return self._result

        fa = func(a)
        for i in range(max_iterations):
            midpoint = (a + b) / 2.0
            f_mid = func(midpoint)
            check_function_value(f_mid, midpoint, "bisection")
            self.iterations = i + 1
            if abs(f_mid) < epsilon:
                self.converged = True
                self._result = (float(midpoint), float(abs(f_mid)))
                return self._result
            elif np.sign(f_mid) != np.sign(fa):
                b = midpoint
            else:
                a, fa = midpoint, f_mid

        warn_max_iterations(max_iterations)
        midpoint = (a + b) / 2.0
        self._result = (float(midpoint), float(abs(func(midpoint))))
        return self._result

    def plot(self, ax=None, show=True):
        """
        Plot fungsi f(x) dengan rentang [a,b] (diperlebar bila akar di luar rentang).
        Hasil calculate() dipakai ulang, kecuali input diubah setelah calculate().
        Returns:
            (fig, ax)
        """
        func = self.func
        result, error = cached_result(self)

        lo, hi = plot_range(self.a, self.b, result)
        x = np.linspace(lo, hi, 100)
        y = evaluate(func, x)

        return plot_result(x, y, result, func, ax=ax, show=show)


class falseposition:
    """
    Kelas untuk mencari akar dari fungsi f menggunakan metode false position
    Attributes:
    func            : fungsi yang akan dicari akarnya
    a               : batas bawah interval
    b               : batas atas interval
    epsilon         : toleransi kesalahan (pada |f(x)|)
    max_iterations  : jumlah iterasi maksimum
    iterations      : jumlah iterasi yang dilakukan (diisi oleh calculate())
    converged       : True jika toleransi tercapai (diisi oleh calculate())
    """
    _inputs = ('func', 'a', 'b', 'epsilon', 'max_iterations')

    def __init__(self, func, a, b, epsilon=0.001, max_iterations=1000):
        validate_common(func, epsilon, max_iterations)
        self.func = func
        self.a = float(a)
        self.b = float(b)
        self.epsilon = float(epsilon)
        self.max_iterations = int(max_iterations)
        self.iterations = 0
        self.converged = False
        self._result = None

    def calculate(self):
        """
        Menghitung akar dari fungsi func menggunakan metode false position
        Returns:
            (root, error) : akar dalam interval [a, b] dan error = residual |f(root)|.
                            Jika iterasi maksimum tercapai, root adalah estimasi c terakhir.
        Raises:
            ValueError      : jika a atau b tidak hingga, a == b, atau f(a) dan f(b) bertanda sama
            ArithmeticError : jika f bernilai tak hingga / NaN di dalam bracket
        """
        a, b = self.a, self.b
        func = self.func
        epsilon = self.epsilon
        max_iterations = self.max_iterations
        self.iterations, self.converged = 0, False
        start_calculation(self)

        endpoint = check_bracket(func, a, b)
        if endpoint is not None:
            self.converged = True
            self._result = (float(endpoint), 0.0)
            return self._result

        fa, fb = func(a), func(b)
        c, fc = a, fa
        for i in range(max_iterations):
            c = b - fb * (a - b) / (fa - fb)
            fc = func(c)
            check_function_value(fc, c, "false position")
            self.iterations = i + 1
            if abs(fc) < epsilon:
                self.converged = True
                self._result = (float(c), float(abs(fc)))
                return self._result
            elif np.sign(fc) != np.sign(fa):
                b, fb = c, fc
            else:
                a, fa = c, fc

        warn_max_iterations(max_iterations)
        self._result = (float(c), float(abs(fc)))
        return self._result

    def plot(self, ax=None, show=True):
        """
        Plot fungsi f(x) dengan rentang [a,b] (diperlebar bila akar di luar rentang).
        Hasil calculate() dipakai ulang, kecuali input diubah setelah calculate().
        Returns:
            (fig, ax)
        """
        func = self.func
        result, error = cached_result(self)

        lo, hi = plot_range(self.a, self.b, result)
        x = np.linspace(lo, hi, 100)
        y = evaluate(func, x)

        return plot_result(x, y, result, func, ax=ax, show=show)

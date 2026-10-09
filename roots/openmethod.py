import numpy as np
from roots.utils import (plot_result, validate_common, check_bracket, relative_error,
                         check_finite, warn_max_iterations, evaluate, plot_range,
                         validate_number, check_function_value, start_calculation, cached_result)


class newtraph:
    """
    Kelas untuk mencari akar dari fungsi f(x) menggunakan metode Newton-Raphson
    Attributes:
        func            : fungsi yang akan dicari akarnya
        x_0             : tebakan awal
        dfunc           : turunan dari func, f'(x)
        epsilon         : toleransi kesalahan (pada error relatif)
        max_iterations  : jumlah iterasi maksimum
        iterations      : jumlah iterasi yang dilakukan (diisi oleh calculate())
        converged       : True jika toleransi tercapai (diisi oleh calculate())
    """
    _inputs = ('func', 'dfunc', 'x_0', 'epsilon', 'max_iterations')

    def __init__(self, f, x_0, dfunc, epsilon=0.001, max_iterations=1000):
        validate_common(f, epsilon, max_iterations)
        if not callable(dfunc):
            raise TypeError(f"dfunc harus berupa fungsi (callable), bukan {type(dfunc).__name__}")
        self.func = f
        self.dfunc = dfunc
        self.x_0 = float(x_0)
        self.epsilon = float(epsilon)
        self.max_iterations = int(max_iterations)
        self.iterations = 0
        self.converged = False
        self._result = None

    def calculate(self):
        """
        Menghitung akar dari fungsi func menggunakan metode Newton-Raphson
        Returns:
            (root, error) : akar dan error = langkah relatif |x_baru - x| / |x_baru|
                            (selisih absolut jika x_baru = 0)
        Raises:
            ZeroDivisionError : jika f'(x) = 0
            ArithmeticError   : jika iterasi divergen (nilai tak hingga / NaN)
        """
        func, dfunc = self.func, self.dfunc
        epsilon, max_iterations = self.epsilon, self.max_iterations
        x_0 = self.x_0
        result, error = x_0, np.inf
        self.iterations, self.converged = 0, False
        start_calculation(self)

        for i in range(max_iterations):
            self.iterations = i + 1
            f_x0 = float(func(x_0))
            if f_x0 == 0:
                result, error = x_0, 0.0
                self.converged = True
                break
            df_x0 = float(dfunc(x_0))
            if df_x0 == 0:
                raise ZeroDivisionError(
                    f"Turunan f'(x) = 0 pada x = {x_0}, metode Newton-Raphson tidak dapat dilanjutkan.")
            result = x_0 - f_x0 / df_x0
            check_finite(result, "Newton-Raphson")
            error = relative_error(result, x_0)
            if error < epsilon:
                self.converged = True
                break
            x_0 = result
        else:
            warn_max_iterations(max_iterations)

        self._result = (float(result), float(error))
        return self._result

    def plot(self, ax=None, show=True):
        """
        Plot fungsi f(x) dengan rentang [x_0 - 1, x_0 + 1] (diperlebar bila akar di luar rentang)
        Returns:
            (fig, ax)
        """
        func = self.func
        result, error = cached_result(self)

        lo, hi = plot_range(self.x_0 - 1, self.x_0 + 1, result)
        x = np.linspace(lo, hi, 100)
        y = evaluate(func, x)

        return plot_result(x, y, result, func, ax=ax, show=show)


class secant:
    """
    Kelas untuk mencari akar dari fungsi f(x) menggunakan metode Secant
    Attributes:
        func            : fungsi yang akan dicari akarnya
        x_0             : tebakan awal pertama
        x_1             : tebakan awal kedua
        epsilon         : toleransi kesalahan (pada error relatif)
        max_iterations  : jumlah iterasi maksimum
        iterations      : jumlah iterasi yang dilakukan (diisi oleh calculate())
        converged       : True jika toleransi tercapai (diisi oleh calculate())
    """
    _inputs = ('func', 'x_0', 'x_1', 'epsilon', 'max_iterations')

    def __init__(self, f, x_0, x_1, epsilon=0.001, max_iterations=1000):
        validate_common(f, epsilon, max_iterations)
        if x_0 == x_1:
            raise ValueError(f"x_0 dan x_1 harus berbeda (x_0 = x_1 = {x_0})")
        self.func = f
        self.x_0 = float(x_0)
        self.x_1 = float(x_1)
        self.epsilon = float(epsilon)
        self.max_iterations = int(max_iterations)
        self.iterations = 0
        self.converged = False
        self._result = None

    def calculate(self):
        """
        Menghitung akar dari fungsi func menggunakan metode Secant
        Returns:
            (root, error) : akar dan error = langkah relatif |x_1 - x_0| / |x_1|
                            (selisih absolut jika x_1 = 0), diuji untuk pasangan awal dan
                            setelah tiap estimasi baru
        Raises:
            ZeroDivisionError : jika f(x_0) = f(x_1)
            ArithmeticError   : jika iterasi divergen (nilai tak hingga / NaN)
        """
        func = self.func
        epsilon = self.epsilon
        max_iterations = self.max_iterations
        x_0, x_1 = self.x_0, self.x_1
        error = relative_error(x_1, x_0)
        self.iterations, self.converged = 0, False
        start_calculation(self)

        # Pasangan tebakan awal yang sudah cukup dekat
        if error < epsilon:
            self.converged = True
            self._result = (float(x_1), float(error))
            return self._result

        for i in range(max_iterations):
            f_x0, f_x1 = float(func(x_0)), float(func(x_1))
            if f_x1 == 0:
                self.converged = True
                self._result = (float(x_1), 0.0)
                return self._result
            if f_x0 == f_x1:
                raise ZeroDivisionError(
                    f"f(x_0) = f(x_1) = {f_x0} (x_0 = {x_0}, x_1 = {x_1}), "
                    "metode Secant tidak dapat dilanjutkan.")

            # Menghitung nilai baru dengan metode Secant
            x_new = x_1 - f_x1 * (x_0 - x_1) / (f_x0 - f_x1)
            check_finite(x_new, "Secant")
            self.iterations = i + 1
            # Update nilai untuk iterasi berikutnya, lalu uji estimasi baru
            x_0, x_1 = x_1, x_new
            error = relative_error(x_1, x_0)
            if error < epsilon:
                self.converged = True
                self._result = (float(x_1), float(error))
                return self._result

        warn_max_iterations(max_iterations)
        self._result = (float(x_1), float(error))
        return self._result

    def plot(self, ax=None, show=True):
        """
        Plot fungsi f(x) dengan rentang [x_0 - 1, x_1 + 1] (diperlebar bila akar di luar rentang)
        Returns:
            (fig, ax)
        """
        func = self.func
        result, error = cached_result(self)

        lo, hi = plot_range(min(self.x_0, self.x_1) - 1, max(self.x_0, self.x_1) + 1, result)
        x = np.linspace(lo, hi, 100)
        y = evaluate(func, x)

        return plot_result(x, y, result, func, ax=ax, show=show)


class modifiedsecant:
    """
    Kelas untuk mencari akar dari fungsi f(x) menggunakan metode Modified Secant
    Attributes:
        func            : fungsi yang akan dicari akarnya
        x_0             : tebakan awal
        delta           : perubahan kecil (absolut) pada x_0
        epsilon         : toleransi kesalahan (pada error relatif)
        max_iterations  : jumlah iterasi maksimum
        iterations      : jumlah iterasi yang dilakukan (diisi oleh calculate())
        converged       : True jika toleransi tercapai (diisi oleh calculate())
    """
    _inputs = ('func', 'x_0', 'delta', 'epsilon', 'max_iterations')

    def __init__(self, f, x_0, delta=0.001, epsilon=0.001, max_iterations=1000):
        validate_common(f, epsilon, max_iterations)
        if delta == 0:
            raise ValueError("delta tidak boleh 0")
        self.func = f
        self.x_0 = float(x_0)
        self.delta = float(delta)
        self.epsilon = float(epsilon)
        self.max_iterations = int(max_iterations)
        self.iterations = 0
        self.converged = False
        self._result = None

    def calculate(self):
        """
        Menghitung akar dari fungsi func menggunakan metode Modified Secant
        Returns:
            (root, error) : akar dan error = langkah relatif |x_baru - x| / |x_baru|
                            (selisih absolut jika x_baru = 0)
        Raises:
            ZeroDivisionError : jika f(x + delta) = f(x)
            ArithmeticError   : jika iterasi divergen (nilai tak hingga / NaN)
        """
        func = self.func
        epsilon = self.epsilon
        max_iterations = self.max_iterations
        x_0, delta = self.x_0, self.delta
        x_new, error = x_0, np.inf
        self.iterations, self.converged = 0, False
        start_calculation(self)

        for i in range(max_iterations):
            self.iterations = i + 1
            f_x0 = float(func(x_0))
            if f_x0 == 0:
                x_new, error = x_0, 0.0
                self.converged = True
                break
            f_x1 = float(func(x_0 + delta))
            if f_x1 == f_x0:
                raise ZeroDivisionError(
                    f"f(x + delta) = f(x) = {f_x0} pada x = {x_0}, "
                    "metode Modified Secant tidak dapat dilanjutkan.")
            x_new = x_0 - f_x0 * delta / (f_x1 - f_x0)
            check_finite(x_new, "Modified Secant")
            error = relative_error(x_new, x_0)

            if error < epsilon:
                self.converged = True
                break

            x_0 = x_new
        else:
            warn_max_iterations(max_iterations)

        self._result = (float(x_new), float(error))
        return self._result

    def plot(self, ax=None, show=True):
        """
        Plot fungsi f(x) dengan rentang [x_0 - 1, x_0 + 1] (diperlebar bila akar di luar rentang)
        Returns:
            (fig, ax)
        """
        func = self.func
        result, error = cached_result(self)

        lo, hi = plot_range(self.x_0 - 1, self.x_0 + 1, result)
        x = np.linspace(lo, hi, 100)
        y = evaluate(func, x)

        return plot_result(x, y, result, func, ax=ax, show=show)


class brent:
    """
    Kelas untuk mencari akar dari fungsi f(x) menggunakan metode Brent
    Attributes:
        func            : fungsi yang akan dicari akarnya
        a               : batas bawah interval
        b               : batas atas interval
        epsilon         : toleransi relatif
        abs_epsilon     : toleransi absolut
        max_iterations  : jumlah iterasi maksimum
        iterations      : jumlah iterasi yang dilakukan (diisi oleh calculate())
        converged       : True jika toleransi tercapai (diisi oleh calculate())
    """
    _inputs = ('func', 'a', 'b', 'epsilon', 'abs_epsilon', 'max_iterations')

    def __init__(self, f, a, b, epsilon=1e-6, abs_epsilon=1e-6, max_iterations=1000):
        validate_common(f, epsilon, max_iterations)
        try:
            abs_eps = float(abs_epsilon)
        except (TypeError, ValueError):
            raise ValueError(f"abs_epsilon harus berupa bilangan, bukan {abs_epsilon!r}") from None
        if not np.isfinite(abs_eps) or abs_eps <= 0:
            raise ValueError(f"abs_epsilon harus bilangan positif, bukan {abs_epsilon!r}")
        self.func = f
        self.a = float(a)
        self.b = float(b)
        self.epsilon = float(epsilon)
        self.max_iterations = int(max_iterations)
        self.abs_epsilon = float(abs_epsilon)
        self.iterations = 0
        self.converged = False
        self._result = None

    def calculate(self):
        """
        Menghitung akar dari fungsi func menggunakan metode Brent
        Returns:
            (root, error) : akar b dan error = setengah lebar bracket akhir |c - b| / 2, dengan
                            c titik lawan (f(b) dan f(c) berbeda tanda), sehingga akar sejati ada
                            di [root - 2*error, root + 2*error]. error = 0.0 jika f(root) tepat 0
                            (termasuk akar di salah satu batas). Definisi ini juga berlaku saat
                            iterasi maksimum tercapai.
        Raises:
            ValueError      : jika a atau b tidak hingga, a == b, atau f(a) dan f(b) bertanda sama
            ArithmeticError : jika f bernilai tak hingga / NaN di dalam bracket
        """
        func = self.func
        a, b = self.a, self.b
        epsilon = self.epsilon
        max_iterations = self.max_iterations
        abs_epsilon = self.abs_epsilon
        self.iterations, self.converged = 0, False
        start_calculation(self)

        endpoint = check_bracket(func, a, b)
        if endpoint is not None:
            self.converged = True
            self._result = (float(endpoint), 0.0)
            return self._result

        fa = float(func(a))
        fb = float(func(b))
        c, d = 0.0, 0.0
        s_pre = s_cur = b - a

        # Tiap putaran: perbarui bracket [b, c], uji konvergensi, lalu (jika iterasi masih
        # tersedia) hitung estimasi baru. Pengujian dilakukan juga setelah estimasi terakhir.
        while True:
            if fb == 0:
                self.converged = True
                self._result = (float(b), 0.0)
                return self._result

            if fa != 0 and np.sign(fa) != np.sign(fb):
                c = a
                d = fa
                s_pre = s_cur = b - a

            if abs(d) < abs(fb):
                a, b = b, c
                c = a
                fa, fb = fb, d
                d = fa

            delta = (abs_epsilon + epsilon * abs(b)) / 2
            s_bis = (c - b) / 2

            if abs(s_bis) < delta:
                self.converged = True
                self._result = (float(b), float(abs(s_bis)))
                return self._result

            if self.iterations == max_iterations:
                break
            self.iterations += 1
            s_try = None
            if abs(s_pre) > delta and abs(fb) < abs(fa):
                if a == c:
                    # Linear interpolation
                    if fb != fa:
                        s_try = -fb * (b - a) / (fb - fa)
                else:
                    # Quadratic extrapolation
                    d_pre = (fa - fb) / (a - b)
                    d_blk = (d - fb) / (c - b)
                    numerator = -fb * (d * d_blk - fa * d_pre)
                    denominator = d_blk * d_pre * (d - fa)
                    if denominator != 0:
                        s_try = numerator / denominator
            if s_try is not None and 2 * abs(s_try) < min(abs(s_pre), 3 * (abs(s_bis) - delta)):
                s_pre = s_cur
                s_cur = s_try
            else:
                s_pre = s_bis
                s_cur = s_bis

            a = b
            fa = fb
            if abs(s_cur) > delta:
                b += s_cur
            else:
                b += delta if s_bis > 0 else -delta

            fb = float(func(b))
            check_function_value(fb, b, "Brent")

        warn_max_iterations(max_iterations)
        self._result = (float(b), float(abs(s_bis)))
        return self._result

    def plot(self, ax=None, show=True):
        """
        Plot fungsi f(x) dengan rentang [a - 1, b + 1]
        Returns:
            (fig, ax)
        """
        func = self.func
        result, error = cached_result(self)

        lo, hi = plot_range(min(self.a, self.b) - 1, max(self.a, self.b) + 1, result)
        x = np.linspace(lo, hi, 100)
        y = evaluate(func, x)

        return plot_result(x, y, result, func, ax=ax, show=show)


class fixedpoint:
    """
    Kelas untuk mencari akar x = g(x) menggunakan iterasi titik tetap: x_(i+1) = g(x_i)
    (akar dari f(x) = g(x) - x)
    Attributes:
        func            : fungsi g(x)
        x_0             : tebakan awal
        epsilon         : toleransi relatif (pada langkah relatif |x_baru - x| / |x_baru|)
        max_iterations  : jumlah iterasi maksimum
        abs_epsilon     : toleransi absolut (pada langkah |x_baru - x|), agar akar di x = 0 tetap
                          bisa ditemukan; dibuat sangat kecil agar akar kecil tak nol tetap
                          dihitung dengan ketelitian relatif
        iterations      : jumlah iterasi yang dilakukan (diisi oleh calculate())
        converged       : True jika toleransi tercapai (diisi oleh calculate())
    """
    _inputs = ('func', 'x_0', 'epsilon', 'max_iterations', 'abs_epsilon')

    def __init__(self, g, x_0, epsilon=0.001, max_iterations=1000, abs_epsilon=1e-15):
        validate_common(g, epsilon, max_iterations)
        try:
            abs_eps = float(abs_epsilon)
        except (TypeError, ValueError):
            raise ValueError(f"abs_epsilon harus berupa bilangan, bukan {abs_epsilon!r}") from None
        if not np.isfinite(abs_eps) or abs_eps <= 0:
            raise ValueError(f"abs_epsilon harus bilangan positif, bukan {abs_epsilon!r}")
        self.func = g
        self.x_0 = validate_number(x_0, "x_0")
        self.epsilon = float(epsilon)
        self.max_iterations = int(max_iterations)
        self.abs_epsilon = abs_eps
        self.iterations = 0
        self.converged = False
        self._result = None

    def calculate(self):
        """
        Menghitung akar x = g(x) menggunakan iterasi titik tetap
        Returns:
            (root, error) : akar dan error = langkah relatif |x_baru - x| / |x_baru| (selisih
                            absolut jika x_baru == 0). Konvergen jika langkah relatif < epsilon,
                            atau jika langkah absolut |x_baru - x| < abs_epsilon (untuk akar di
                            atau sangat dekat x = 0); pada kasus terakhir error = langkah absolut.
                            Diuji setelah tiap iterasi baru
        Raises:
            ValueError      : jika x_0 atau abs_epsilon tidak valid (di __init__)
            ArithmeticError : jika iterasi divergen (nilai tak hingga / NaN, termasuk overflow)
        """
        g = self.func
        epsilon, max_iterations = self.epsilon, self.max_iterations
        abs_epsilon = self.abs_epsilon
        x_old = self.x_0
        result, error = x_old, np.inf
        self.iterations, self.converged = 0, False
        start_calculation(self)

        for i in range(max_iterations):
            self.iterations = i + 1
            # errstate: overflow NumPy menjadi inf (lalu ArithmeticError), bukan RuntimeWarning
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                result = float(g(x_old))
            check_finite(result, "fixed-point")
            error = relative_error(result, x_old)
            if error < epsilon:
                self.converged = True
                break
            step = abs(result - x_old)
            if step < abs_epsilon:
                error = step
                self.converged = True
                break
            x_old = result
        else:
            warn_max_iterations(max_iterations)

        self._result = (float(result), float(error))
        return self._result

    def plot(self, ax=None, show=True):
        """
        Plot f(x) = g(x) - x dengan rentang [x_0 - 1, x_0 + 1] (diperlebar bila akar di luar rentang).
        Hasil calculate() dipakai ulang, kecuali input diubah setelah calculate().
        Returns:
            (fig, ax)
        """
        g = self.func
        result, error = cached_result(self)

        def func(x):
            return g(x) - x

        lo, hi = plot_range(self.x_0 - 1, self.x_0 + 1, result)
        x = np.linspace(lo, hi, 100)
        y = evaluate(func, x)

        return plot_result(x, y, result, func, ax=ax, show=show)

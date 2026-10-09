import numbers

import numpy as np

from roots.utils import (validate_common, relative_error, warn_max_iterations,
                         start_calculation, cached_result)
from integral.utils import validate_integral, function_values, plot_integral


# Baris k menambah 2^(k-1) titik tengah baru, jadi max_iterations = 25 berarti
# sekitar 3.4e7 evaluasi fungsi; batas ini mencegah perhitungan yang tidak pernah selesai.
ROMBERG_MAX_ITERATIONS = 25

# Konvergensi baru diuji setelah baris ke-2 ditambahkan, agar kebetulan T(1) = T(2)
# (misalnya integran yang bernilai 0 di a, b dan (a+b)/2) tidak dianggap konvergen.
ROMBERG_MIN_ITERATIONS = 2


class romberg:
    """
    Kelas untuk menghitung integral f(x) pada [a, b] dengan integrasi Romberg
    Tabel Romberg dibangun dari estimasi trapesium dengan n = 1, 2, 4, ..., 2^k segmen.
    Tiap baris baru diekstrapolasi dengan
        I_(j,k) = (4^k I_(j+1,k-1) - I_(j,k-1)) / (4^k - 1)
    Attributes:
        func            : fungsi yang diintegralkan
        a, b            : batas integrasi (a > b menghasilkan integral negatif)
        epsilon         : toleransi kesalahan (pada error relatif)
        max_iterations  : jumlah baris maksimum yang ditambahkan setelah baris pertama
                          (bilangan bulat 1 ... 25)
        iterations      : jumlah baris yang ditambahkan setelah baris pertama (diisi oleh calculate())
        converged       : True jika toleransi tercapai (diisi oleh calculate())
        table           : tabel Romberg, list baris; baris k berisi k + 1 estimasi (diisi oleh calculate())
    calculate() -> (integral, error)
        error = perubahan relatif estimasi terbaik |I_baru - I_lama| / |I_baru|
                (selisih absolut jika I_baru = 0), diuji setelah tiap baris baru dibangun,
                mulai dari baris ke-2 setelah baris pertama (konvergensi butuh iterations >= 2)
    """
    _inputs = ('func', 'a', 'b', 'epsilon', 'max_iterations')

    def __init__(self, func, a, b, epsilon=1e-8, max_iterations=20):
        validate_integral(func, a, b, 1)
        validate_common(func, epsilon, max_iterations)
        if max_iterations > ROMBERG_MAX_ITERATIONS:
            raise ValueError(
                f"max_iterations harus <= {ROMBERG_MAX_ITERATIONS}, bukan {max_iterations!r}")
        self.func = func
        self.a = float(a)
        self.b = float(b)
        self.epsilon = float(epsilon)
        self.max_iterations = int(max_iterations)
        self.iterations = 0
        self.converged = False
        self.table = []
        self._n_finest = 1
        self._result = None

    def calculate(self):
        """
        Menghitung integral dengan metode Romberg
        Returns:
            (integral, error)
        Raises:
            ArithmeticError : jika f bernilai tak hingga / NaN pada salah satu node
        """
        func, a, b = self.func, self.a, self.b
        epsilon, max_iterations = self.epsilon, self.max_iterations
        self.iterations, self.converged = 0, False
        start_calculation(self)

        fa_fb = function_values(func, np.array([a, b]))
        n = 1
        trap = (b - a) * (fa_fb[0] + fa_fb[1]) / 2
        table = [[float(trap)]]
        best, error = table[0][0], np.inf

        for i in range(max_iterations):
            self.iterations = i + 1
            # Trapesium dengan 2n segmen: pakai ulang hasil n segmen + titik tengah baru
            h_new = (b - a) / (2 * n)
            midpoints = a + h_new * (2 * np.arange(n) + 1)
            trap = trap / 2 + h_new * np.sum(function_values(func, midpoints))
            n *= 2
            row = [float(trap)]
            prev = table[-1]
            for k in range(1, len(prev) + 1):
                factor = 4 ** k
                row.append((factor * row[k - 1] - prev[k - 1]) / (factor - 1))
            table.append(row)
            best_new = row[-1]
            error = relative_error(best_new, best)
            best = best_new
            if self.iterations >= ROMBERG_MIN_ITERATIONS and error < epsilon:
                self.converged = True
                break
        else:
            warn_max_iterations(max_iterations)

        self.table = table
        self._n_finest = n
        self._result = (float(best), float(error))
        return self._result

    def plot(self, ax=None, show=True):
        """
        Plot f(x) pada [a, b] dengan node dari level trapesium terhalus.
        Hasil calculate() dipakai ulang, kecuali input diubah setelah calculate().
        Returns:
            (fig, ax)
        """
        result, error = cached_result(self)
        nodes = np.linspace(self.a, self.b, self._n_finest + 1)
        return plot_integral(self.func, self.a, self.b, nodes, ax=ax, show=show,
                             title=f'Romberg: I = {result:.6g}')


def _gauss_legendre(func, a, b, n):
    """Kuadratur Gauss-Legendre n titik pada [a, b]. Returns (integral, titik-titik x)."""
    t, w = np.polynomial.legendre.leggauss(n)
    x = (b + a) / 2 + (b - a) / 2 * t
    y = function_values(func, x)
    return (b - a) / 2 * np.sum(w * y), x


class gaussquad:
    """
    Kelas untuk menghitung integral f(x) pada [a, b] dengan kuadratur Gauss-Legendre n titik
    (titik dan bobot dari numpy.polynomial.legendre.leggauss, dipetakan ke [a, b])
    Attributes:
        func    : fungsi yang diintegralkan
        a, b    : batas integrasi (a > b menghasilkan integral negatif)
        n       : jumlah titik Gauss (bilangan bulat 1 ... 100)
    calculate() -> (integral, error)
        error = |G_(n+1) - G_n| (selisih dengan hasil memakai satu titik lebih banyak)
    """
    _inputs = ('func', 'a', 'b', 'n')

    def __init__(self, func, a, b, n=3):
        validate_integral(func, a, b, 1)
        if isinstance(n, bool) or not isinstance(n, numbers.Integral):
            raise ValueError(f"n harus bilangan bulat, bukan {n!r}")
        if not 1 <= n <= 100:
            raise ValueError(f"n harus di antara 1 dan 100, bukan {n!r}")
        self.func = func
        self.a = float(a)
        self.b = float(b)
        self.n = int(n)
        self._nodes = None
        self._result = None

    def calculate(self):
        """
        Menghitung integral dengan kuadratur Gauss-Legendre
        Returns:
            (integral, error)
        Raises:
            ArithmeticError : jika f bernilai tak hingga / NaN pada salah satu titik Gauss
        """
        start_calculation(self)
        G_n, nodes = _gauss_legendre(self.func, self.a, self.b, self.n)
        G_n1, _ = _gauss_legendre(self.func, self.a, self.b, self.n + 1)
        self._nodes = nodes
        self._result = (float(G_n), float(abs(G_n1 - G_n)))
        return self._result

    def plot(self, ax=None, show=True):
        """
        Plot f(x) pada [a, b] dengan titik-titik Gauss.
        Hasil calculate() dipakai ulang, kecuali input diubah setelah calculate().
        Returns:
            (fig, ax)
        """
        result, error = cached_result(self)
        return plot_integral(self.func, self.a, self.b, self._nodes, ax=ax, show=show,
                             title=f'Gauss-Legendre ({self.n} titik): I = {result:.6g}')

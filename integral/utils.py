import numbers

import numpy as np
import matplotlib.pyplot as plt

from roots.utils import evaluate


def validate_integral(func, a, b, n, multiple_of=1):
    """
    Validasi input yang dipakai semua metode integrasi.
    Raises:
        TypeError   : jika func tidak callable
        ValueError  : jika a atau b bukan bilangan hingga, a == b, n bukan bilangan bulat,
                      n < multiple_of, atau n bukan kelipatan multiple_of
    Catatan: a > b diperbolehkan dan menghasilkan integral yang bernilai negatif.
    """
    if not callable(func):
        raise TypeError(f"func harus berupa fungsi (callable), bukan {type(func).__name__}")
    for name, value in (("a", a), ("b", b)):
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} harus berupa bilangan, bukan {value!r}") from None
        if not np.isfinite(v):
            raise ValueError(f"{name} harus bilangan hingga, bukan {value!r}")
    if float(a) == float(b):
        raise ValueError(f"a dan b harus berbeda (a = b = {a})")
    if isinstance(n, bool) or not isinstance(n, numbers.Integral):
        raise ValueError(f"n harus bilangan bulat, bukan {n!r}")
    if n < multiple_of:
        raise ValueError(f"n harus >= {multiple_of}, bukan {n!r}")
    if n % multiple_of != 0:
        raise ValueError(f"n harus kelipatan {multiple_of}, bukan {n!r}")


def function_values(func, x):
    """
    Evaluasi func pada titik-titik x; raise ArithmeticError jika ada nilai tak hingga / NaN.
    np.errstate mencegah RuntimeWarning NumPy (pembagian dengan nol, overflow, dll.), sehingga
    pemanggil selalu mendapat ArithmeticError, juga jika warning dijadikan error (-W error).
    """
    with np.errstate(divide='ignore', over='ignore', invalid='ignore', under='ignore'):
        y = np.array(evaluate(func, x), dtype=float)
    if not np.all(np.isfinite(y)):
        raise ArithmeticError("fungsi bernilai tak hingga atau NaN pada salah satu titik integrasi")
    return y


def plot_integral(func, a, b, nodes_x, ax=None, show=True, title='Integrasi numerik',
                  segments=False):
    """
    Plot f(x) pada [a, b], arsir luas di bawah kurva, dan tandai titik-titik node.
    Attributes:
        func     : fungsi f(x)
        a, b     : batas integrasi
        nodes_x  : titik-titik node yang dipakai metode
        ax       : Axes Matplotlib (opsional). Jika None, dibuat figure baru
        show     : jika True, panggil plt.show()
        title    : judul plot
        segments : jika True, gambar garis lurus antar node (aturan trapesium)
    Returns:
        (fig, ax)
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    lo, hi = min(a, b), max(a, b)
    x = np.linspace(lo, hi, 200)
    y = np.asarray(evaluate(func, x), dtype=float)
    nodes_x = np.asarray(nodes_x, dtype=float)
    nodes_y = np.asarray(evaluate(func, nodes_x), dtype=float)

    ax.plot(x, y, label='f(x)')
    ax.fill_between(x, y, 0, alpha=0.3, label='Luas')
    if segments:
        order = np.argsort(nodes_x)
        ax.plot(nodes_x[order], nodes_y[order], 'g-', linewidth=1, label='Segmen')
    ax.plot(nodes_x, nodes_y, 'ro', markersize=4, label='Node')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_title(title)
    ax.set_xlim(lo, hi)
    ax.set_xlabel('x')
    ax.set_ylabel('f(x)')
    ax.legend()
    ax.grid()
    if show:
        plt.show()
    return fig, ax

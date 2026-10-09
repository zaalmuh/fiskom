import numpy as np
import matplotlib.pyplot as plt


def validate_data(x, y):
    """
    Validasi data interpolasi.
    Raises:
        ValueError  : jika x atau y bukan array 1-D, panjangnya berbeda atau < 2,
                      ada nilai tak hingga / NaN, atau ada nilai x yang sama
    Returns:
        (x_arr, y_arr) sebagai array float64
    """
    try:
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("x dan y harus berupa array bilangan") from None
    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError(f"x dan y harus array 1-D, bukan berdimensi {x_arr.ndim} dan {y_arr.ndim}")
    if x_arr.size != y_arr.size:
        raise ValueError(f"panjang x dan y harus sama ({x_arr.size} != {y_arr.size})")
    if x_arr.size < 2:
        raise ValueError(f"dibutuhkan minimal 2 titik data, bukan {x_arr.size}")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("x dan y harus bernilai hingga (tanpa inf / NaN)")
    if np.unique(x_arr).size != x_arr.size:
        raise ValueError("nilai x harus berbeda satu sama lain")
    return x_arr.copy(), y_arr.copy()


def validate_query(xq):
    """
    Validasi titik query. Raises ValueError jika xq bukan bilangan hingga atau kosong.
    Returns:
        xq sebagai array float64 (bisa berdimensi 0 untuk skalar)
    """
    try:
        xq_arr = np.asarray(xq, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"xq harus berupa bilangan atau array bilangan, bukan {xq!r}") from None
    if xq_arr.size == 0:
        raise ValueError("xq tidak boleh kosong")
    if not np.all(np.isfinite(xq_arr)):
        raise ValueError("xq harus bernilai hingga (tanpa inf / NaN)")
    return xq_arr


def to_output(arr):
    """Skalar (array berdimensi 0) menjadi float, selain itu array float64."""
    arr = np.asarray(arr, dtype=float)
    return float(arr) if arr.ndim == 0 else arr


def plot_interpolation(poly, x, y, xq, value, ax=None, show=True, title='Interpolasi'):
    """
    Plot titik data, polinom interpolasi pada [min(x, xq), max(x, xq)] (200 sampel),
    dan titik query (merah).
    Returns:
        (fig, ax)
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    xq_flat = np.atleast_1d(xq).ravel()
    lo = min(np.min(x), np.min(xq_flat))
    hi = max(np.max(x), np.max(xq_flat))
    xs = np.linspace(lo, hi, 200)

    ax.plot(xs, poly(xs), label='Polinom')
    ax.plot(x, y, 'ko', label='Data')
    ax.plot(xq_flat, np.atleast_1d(value).ravel(), 'ro', label='Query')
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.legend()
    ax.grid()
    if show:
        plt.show()
    return fig, ax

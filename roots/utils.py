import numbers
import warnings

import numpy as np
import matplotlib.pyplot as plt


def validate_common(func, epsilon, max_iterations):
    """
    Validasi input yang dipakai semua metode pencarian akar.
    Raises:
        TypeError   : jika func tidak callable
        ValueError  : jika epsilon <= 0 (atau bukan bilangan hingga), atau
                      max_iterations < 1 (atau bukan bilangan bulat)
    """
    if not callable(func):
        raise TypeError(f"func harus berupa fungsi (callable), bukan {type(func).__name__}")
    try:
        eps = float(epsilon)
    except (TypeError, ValueError):
        raise ValueError(f"epsilon harus berupa bilangan, bukan {epsilon!r}") from None
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError(f"epsilon harus bilangan positif, bukan {epsilon!r}")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, numbers.Integral):
        raise ValueError(f"max_iterations harus bilangan bulat, bukan {max_iterations!r}")
    if max_iterations < 1:
        raise ValueError(f"max_iterations harus >= 1, bukan {max_iterations!r}")


def check_bracket(func, a, b):
    """
    Periksa interval [a, b] untuk metode bracketing.
    Raises:
        ValueError  : jika a atau b tidak hingga, a == b, f(a) atau f(b) tidak hingga,
                      atau f(a)*f(b) > 0
    Returns:
        a (atau b) jika f(a) == 0 (atau f(b) == 0), selain itu None
    """
    if not (np.isfinite(a) and np.isfinite(b)):
        raise ValueError(f"a dan b harus bilangan hingga (a = {a}, b = {b})")
    if a == b:
        raise ValueError(f"a dan b harus berbeda (a = b = {a})")
    fa, fb = func(a), func(b)
    if not (np.isfinite(fa) and np.isfinite(fb)):
        raise ValueError(f"f(a) dan f(b) harus bernilai hingga (f(a) = {fa}, f(b) = {fb})")
    if fa == 0:
        return a
    if fb == 0:
        return b
    if np.sign(fa) == np.sign(fb):
        raise ValueError(
            f"f(a) dan f(b) harus memiliki tanda yang berbeda (f(a) = {fa}, f(b) = {fb})")
    return None


def relative_error(x_new, x_old):
    """
    Error relatif |x_new - x_old| / |x_new|. Jika x_new == 0, dipakai selisih absolut
    agar akar di x = 0 tetap bisa ditemukan.
    """
    diff = abs(x_new - x_old)
    if x_new != 0:
        return diff / abs(x_new)
    return diff


def validate_number(value, name):
    """
    Pastikan value bilangan real hingga.
    Raises:
        ValueError  : jika value bukan bilangan atau tidak hingga (inf / NaN)
    Returns:
        value sebagai float
    """
    if isinstance(value, bool):
        raise ValueError(f"{name} harus berupa bilangan, bukan {value!r}")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} harus berupa bilangan, bukan {value!r}") from None
    if not np.isfinite(v):
        raise ValueError(f"{name} harus bilangan hingga, bukan {value!r}")
    return v


def check_finite(x, method):
    """Raise ArithmeticError jika iterasi menghasilkan nilai tak hingga atau NaN."""
    if not np.isfinite(x):
        raise ArithmeticError(f"iteration diverged ({method}): nilai iterasi menjadi {x}")


def check_function_value(fx, x, method):
    """Raise ArithmeticError jika f(x) di dalam bracket bernilai tak hingga atau NaN."""
    if not np.isfinite(fx):
        raise ArithmeticError(f"f(x) tidak hingga atau NaN ({method}): f({x}) = {fx}")


def warn_max_iterations(max_iterations):
    """Peringatan (RuntimeWarning) ketika iterasi maksimum tercapai."""
    warnings.warn(
        f"Iterasi maksimum {max_iterations} tercapai, akar mungkin tidak ditemukan.",
        RuntimeWarning, stacklevel=3)


def evaluate(func, x):
    """
    Evaluasi func pada array x. Jika func tidak mendukung array (misalnya memakai
    math.sin atau if), func dievaluasi satu per satu.
    """
    try:
        y = np.asarray(func(x), dtype=float)
    except Exception:
        y = np.array([func(xi) for xi in x], dtype=float)
    return np.broadcast_to(y, np.shape(x))


def _freeze(value):
    """Nilai yang bisa dibandingkan dengan ==; array disalin sebagai (shape, dtype, bytes)."""
    if isinstance(value, np.ndarray):
        return ('array', value.shape, value.dtype.str, value.tobytes())
    if isinstance(value, (list, tuple)):
        return (type(value).__name__,) + tuple(_freeze(v) for v in value)
    return value


def input_key(solver):
    """Snapshot atribut input solver (nama-nama di solver._inputs)."""
    return tuple(_freeze(getattr(solver, name)) for name in solver._inputs)


def start_calculation(solver):
    """
    Dipanggil di awal calculate(): hapus hasil lama dan simpan snapshot input,
    agar plot() tahu input mana yang dipakai untuk hasil yang tersimpan.
    """
    solver._result = None
    solver._result_key = input_key(solver)


def cached_result(solver):
    """
    Hasil calculate() yang tersimpan. calculate() dipanggil ulang jika belum pernah dijalankan,
    atau jika atribut input (misalnya a, b, epsilon, func) diubah setelah calculate().
    """
    if solver._result is None or getattr(solver, '_result_key', None) != input_key(solver):
        solver.calculate()
    return solver._result


def plot_range(lo, hi, root):
    """Rentang plot [lo, hi] yang diperlebar agar akar ikut terlihat."""
    lo, hi = min(lo, hi), max(lo, hi)
    if root < lo or root > hi:
        lo, hi = min(lo, root), max(hi, root)
        margin = 0.1 * (hi - lo)
        lo, hi = lo - margin, hi + margin
    return lo, hi


def plot_result(x, y, result, func, ax=None, show=True):
    """
    Plot f(x) dan tandai akar dengan titik merah.
    Attributes:
        x, y    : data fungsi
        result  : akar yang ditemukan
        func    : fungsi f(x)
        ax      : Axes Matplotlib (opsional). Jika None, dibuat figure baru
        show    : jika True, panggil plt.show()
    Returns:
        (fig, ax)
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    y = np.asarray(y, dtype=float)

    ax.plot(x, y, label='f(x)')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.plot([result], [func(result)], 'ro', label='Akar')
    ax.set_title('Plot fungsi f(x)')
    ax.set_xlim(x[0], x[-1])
    y_finite = y[np.isfinite(y)]
    if y_finite.size:
        y_min, y_max = min(np.min(y_finite), 0.0), max(np.max(y_finite), 0.0)
    else:
        y_min, y_max = 0.0, 0.0
    if y_min == y_max:
        y_min, y_max = y_min - 1, y_max + 1
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel('x')
    ax.set_ylabel('f(x)')
    ax.legend()
    ax.grid()
    if show:
        plt.show()
    return fig, ax

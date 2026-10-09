import math
import numbers

import numpy as np

from roots.utils import check_finite


def _as_state(value):
    """Ubah nilai menjadi array 1-D float64."""
    return np.atleast_1d(np.asarray(value, dtype=float))


def validate_ivp(dydt, tspan, y0, h):
    """
    Validasi input masalah nilai awal (initial value problem).
    Raises:
        TypeError   : jika dydt tidak callable
        ValueError  : jika tspan bukan 2 bilangan hingga dengan tf > t0, h tidak hingga atau h <= 0,
                      y0 kosong / tidak hingga / bukan 1-D, atau panjang dydt(t0, y0) berbeda dengan y0
    Returns:
        (t0, tf, y0_array)
    """
    if not callable(dydt):
        raise TypeError(f"dydt harus berupa fungsi (callable), bukan {type(dydt).__name__}")
    try:
        t0, tf = (float(v) for v in tspan)
    except (TypeError, ValueError):
        raise ValueError(f"tspan harus berupa 2 bilangan (t0, tf), bukan {tspan!r}") from None
    if not (np.isfinite(t0) and np.isfinite(tf)):
        raise ValueError(f"t0 dan tf harus bilangan hingga, bukan {tspan!r}")
    if tf <= t0:
        raise ValueError(f"tf harus lebih besar dari t0 (t0 = {t0}, tf = {tf})")
    if isinstance(h, bool) or not isinstance(h, numbers.Real):
        raise ValueError(f"h harus berupa bilangan, bukan {h!r}")
    h = float(h)
    if not np.isfinite(h) or h <= 0:
        raise ValueError(f"h harus bilangan positif, bukan {h!r}")
    try:
        y0_arr = _as_state(y0)
    except (TypeError, ValueError):
        raise ValueError(f"y0 harus berupa bilangan atau array bilangan, bukan {y0!r}") from None
    if y0_arr.ndim != 1 or y0_arr.size == 0:
        raise ValueError(f"y0 harus berupa skalar atau array 1-D yang tidak kosong, bukan {y0!r}")
    if not np.all(np.isfinite(y0_arr)):
        raise ValueError(f"y0 harus bernilai hingga, bukan {y0!r}")
    f0 = _as_state(dydt(t0, y0_arr.copy()))
    if f0.shape != y0_arr.shape:
        raise ValueError(
            f"dydt(t0, y0) harus memiliki panjang {y0_arr.size} (sama dengan y0), bukan {f0.size}")
    return t0, tf, y0_arr


def time_grid(t0, tf, h):
    """
    Grid waktu t0, t0 + h, ..., tf. Jumlah langkah n = ceil((tf - t0)/h) (toleransi 1e-12);
    langkah terakhir diperpendek agar grid berakhir tepat di tf.
    """
    ratio = (tf - t0) / h
    n = max(1, math.ceil(ratio - 1e-12 * max(1.0, ratio)))
    t = t0 + h * np.arange(n + 1, dtype=float)
    t[-1] = tf
    return t


def integrate(step, dydt, t0, tf, y0, h, method):
    """
    Loop integrasi bersama. step(f, t, y, h) mengembalikan y pada t + h.
    Returns:
        (t, Y) dengan t berbentuk (n+1,) dan Y berbentuk (n+1, m)
    Raises:
        ArithmeticError : jika state menjadi tak hingga / NaN
    """
    def f(t, y):
        # Salinan: dydt yang mengubah y di tempat tidak boleh merusak state / solusi tersimpan
        return _as_state(dydt(t, y.copy()))

    t = time_grid(t0, tf, h)
    Y = np.empty((t.size, y0.size), dtype=float)
    Y[0] = y0
    with np.errstate(over='ignore', invalid='ignore'):
        for i in range(t.size - 1):
            y_next = step(f, t[i], Y[i], t[i + 1] - t[i])
            bad = ~np.isfinite(y_next)
            if np.any(bad):
                check_finite(float(y_next[bad][0]), method)
            Y[i + 1] = y_next
    return t, Y

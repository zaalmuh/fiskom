"""Tabel fungsi uji bersama: (nama, f, df, bracket, tebakan awal, akar sebenarnya)."""
import math

import numpy as np

CASES = [
    ("cubic", lambda x: x**3 - 2*x - 5, lambda x: 3*x**2 - 2, (2.0, 4.0), 3.0, 2.0945514815423265),
    ("cos", lambda x: np.cos(x) - x, lambda x: -np.sin(x) - 1, (0.0, 1.0), 0.5, 0.7390851332151607),
    ("sqrt2", lambda x: x**2 - 2, lambda x: 2*x, (0.0, 2.0), 1.5, math.sqrt(2)),
    ("exp", lambda x: np.exp(x) - 10, lambda x: np.exp(x), (0.0, 5.0), 2.0, math.log(10)),
]

CASE_IDS = [c[0] for c in CASES]


def cubic(x):
    return x**3 - 2*x - 5


def dcubic(x):
    return 3*x**2 - 2


CUBIC_ROOT = 2.0945514815423265

# Fiskom : Library Fisika Komputasi untuk Mahasiswa

---

Fiskom adalah library Python yang dirancang untuk membantu mahasiswa dalam menghitung dan memvisualisasikan berbagai algoritma numerik yang umum digunakan dalam fisika komputasi. Saat ini library ini menyediakan metode pencarian akar fungsi, integrasi numerik, solver persamaan diferensial biasa (masalah nilai awal), dan interpolasi polinom. Library ini menggunakan pendekatan berbasis OOP (Object-Oriented Programming) untuk meningkatkan modularitas dan keterbacaan kode.

## Fitur Utama

- Metode pencarian akar: Bisection, False Position, Newton-Raphson, Secant, Modified Secant, Brent, dan iterasi titik tetap
  - `fixedpoint(g, x_0, epsilon, max_iterations, abs_epsilon=1e-15).calculate()` -> `(akar, error)` untuk
    x = g(x); error = langkah relatif, atau langkah absolut jika iterasi berhenti karena langkah < `abs_epsilon`
    (untuk akar di atau sangat dekat 0)
- Integrasi numerik (`from integral import ...`):
  - `trapezoid(f, a, b, n).calculate()` -> `(integral, error)`: aturan trapesium komposit
  - `simpson13(f, a, b, n).calculate()` -> `(integral, error)`: Simpson 1/3 komposit (n genap)
  - `simpson38(f, a, b, n).calculate()` -> `(integral, error)`: Simpson 3/8 komposit (n kelipatan 3)
  - `romberg(f, a, b, epsilon, max_iterations).calculate()` -> `(integral, error relatif)`: integrasi Romberg
    (`max_iterations` maksimal 25; konvergensi baru diuji mulai iterasi ke-2)
  - `gaussquad(f, a, b, n).calculate()` -> `(integral, error)`: kuadratur Gauss-Legendre n titik
- Persamaan diferensial biasa, masalah nilai awal (`from ode import ...`):
  - `euler(dydt, (t0, tf), y0, h).calculate()` -> `(y, error)`: metode Euler (grid waktu di `solver.t`)
  - `heun(dydt, (t0, tf), y0, h).calculate()` -> `(y, error)`: metode Heun
  - `rk4(dydt, (t0, tf), y0, h).calculate()` -> `(y, error)`: Runge-Kutta orde 4 (juga untuk sistem ODE)
  - Catatan: `y` di dalam `dydt(t, y)` selalu berupa array NumPy 1-D (panjang 1 untuk ODE tunggal).
    Gunakan fungsi NumPy seperti `np.sin(y)` (atau `y[0]`), bukan `math.sin(y)`, yang gagal untuk array.
- Interpolasi polinom (`from interpolate import ...`):
  - `newtint(x, y, xq).calculate()` -> `(nilai, error)`: polinom Newton (beda terbagi)
  - `lagrange(x, y, xq).calculate()` -> `(nilai, error)`: polinom Lagrange
- Dibangun dengan pendekatan OOP untuk modularitas dan keterbacaan
- Visualisasi sederhana hasil perhitungan dengan Matplotlib (`solver.plot()` untuk setiap metode)

## Contoh Penggunaan

Jalankan dari folder root proyek:

```python
from roots.bracketmethod import bisection

# Contoh fungsi yang akan dicari akarnya
def f(x):
    return x**3 - 2*x - 5

solver = bisection(f, 2, 4, 1e-5)
root, error = solver.calculate()
print(f"Akar dari fungsi: {root}")
print(f"Error: {error}")
# Plot fungsi dan hasil
solver.plot()
```

Hasil di konsol:

```
Akar dari fungsi: 2.0945510864257812
Error: 4.410067734994527e-06
```

Setiap kelas mengembalikan tuple `(hasil, error)` dari `calculate()`: `(akar, error)` untuk pencarian akar,
`(integral, error)` untuk integrasi, `(y, error)` untuk ODE, dan `(nilai, error)` untuk interpolasi.
Arti `error` pada pencarian akar: residual |f(akar)| untuk bisection/false position, langkah relatif untuk
Newton-Raphson/secant/modified secant/iterasi titik tetap (untuk iterasi titik tetap: selisih absolut jika
iterasi berhenti karena langkah < `abs_epsilon`), dan setengah lebar
bracket akhir untuk Brent (0 jika f(akar) tepat 0). Arti `error` kelas lain tertulis di daftar fitur dan di
docstring masing-masing kelas.

Atribut `iterations` dan `converged` hanya ada pada kelas iteratif: ketujuh kelas pencarian akar
(`bisection`, `falseposition`, `newtraph`, `secant`, `modifiedsecant`, `brent`, `fixedpoint`) dan `romberg`.
Atribut ini diisi oleh `calculate()`. `solver.plot()` memakai ulang hasil `calculate()`, kecuali ada input
(misalnya `a`, `b` atau `epsilon`) yang diubah setelahnya; dalam hal itu hasilnya dihitung ulang.
Catatan: atribut yang diubah setelah objek dibuat tidak divalidasi ulang (misalnya `simpson13.n = 3` diam-diam
memberi hasil salah), jadi untuk input baru sebaiknya buat objek baru, jangan mengubah atributnya.

## Menjalankan test

```bash
uv sync
uv run pytest
```

Tanpa uv (Windows, memakai virtual environment proyek):

```bash
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install numpy matplotlib scipy pytest
.venv\Scripts\python.exe -m pytest -q
```

![Bisection Method Plot](bisection.png)

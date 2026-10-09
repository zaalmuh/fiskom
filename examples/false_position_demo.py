import os
import sys

# Agar `roots` bisa diimpor saat skrip dijalankan dari root proyek maupun dari folder examples/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roots.bracketmethod import bisection, falseposition
import numpy as np
def f(x):
    return x**3 - 2*x - 5

akar_falseposition = falseposition(f,1, 4, 0.0001)
result, error = akar_falseposition.calculate()
print(f"Akar dengan False Position = {result}")
akar_falseposition.plot()

"""Conjugar los slots equivale a reordenar los coeficientes.

Hay n coeficientes complejos c_0, ..., c_{n-1}, y el grado del anillo es N = 2n.
Raíces de los slots: x_k = exp(i*pi*5^k/N). Todas cumplen x_k^n = i.

Término por término, para m > 0:
    conj(c_m * x^m) = conj(c_m) * x^(-m)        porque |x| = 1
                    = -i * conj(c_m) * x^(n-m)  porque x^n = i
El coeficiente de x^m pasa entonces a x^(n-m), y c_0 solo se conjuga.
"""
import numpy as np


def raiz_slot(N, k):
    # 5^k módulo 2N da el mismo ángulo y evita números enormes
    return np.exp(1j * np.pi * pow(5, k, 2 * N) / N)


def evaluar(coefs, x):
    return sum(c * x**m for m, c in enumerate(coefs))


def conjugar_coefs(coefs):
    n = len(coefs)
    res = np.zeros(n, dtype=complex)
    res[0] = np.conj(coefs[0])
    for m in range(1, n):
        res[n - m] = -1j * np.conj(coefs[m])
    return res


n = 4          # cantidad de slots (potencia de dos)
N = 2 * n      # con este valor se cumple x^n = i
rng = np.random.default_rng(1)
c = rng.uniform(-1, 1, n) + 1j * rng.uniform(-1, 1, n)
c_conj = conjugar_coefs(c)

print("Prueba 1: potencias espejadas, x^(N-i) = -conj(x^i)   (raíz del slot 0)")
x = raiz_slot(N, 0)
for i in range(1, n):
    a, b = x**i, x**(N - i)
    print(f"  x^{i} = {a:+.4f}   x^{N - i} = {b:+.4f}")
    assert np.isclose(b, -np.conj(a))
print("  OK: la parte real cambia de signo y la imaginaria queda igual\n")

print("Prueba 2: p2(x) = conj(p(x)) en todos los slots")
for k in range(n):
    x = raiz_slot(N, k)
    esperado, obtenido = np.conj(evaluar(c, x)), evaluar(c_conj, x)
    print(f"  slot {k}: conj(p(x)) = {esperado:+.4f}   p2(x) = {obtenido:+.4f}")
    assert np.isclose(esperado, obtenido)
print("  OK: coinciden en todos\n")

print("Control: una raíz que no es de los slots (x^n = -i), NO tienen que coincidir")
x = np.exp(1j * np.pi * 3 / N)
esperado, obtenido = np.conj(evaluar(c, x)), evaluar(c_conj, x)
print(f"  conj(p(x)) = {esperado:+.4f}   p2(x) = {obtenido:+.4f}")
assert not np.isclose(esperado, obtenido)
print("  OK: no coinciden, como se esperaba")

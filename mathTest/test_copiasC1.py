import numpy as np
from itertools import combinations, product

# Pruebo las excepciones del producto por la clave (apendice).
# Una falla en c1 llega como h copias, una por cada coeficiente no nulo de la clave.
# Miro cuanto suma al cuadrado del error cada copia, cada par y despues todas las claves.

def raices(N, n):
    return np.array([np.exp(1j*np.pi*pow(5, k, 2*N)/N) for k in range(n)])

def peso(copias, N, n):
    # copias es una lista de (posicion, signo). Una copia comun tiene que pesar 1
    z = raices(N, n)
    cambio = sum(s * (z**p).real for p, s in copias)
    return 2/n * np.sum(cambio**2)


N = 16
n = N//2      # todos los slots, asi se leen todas las copias
z = raices(N, n)

# Una sola copia
for p in range(N):
    esperado = 2 if p == 0 else 0 if p == N//2 else 1
    assert np.isclose(peso([(p, 1)], N, n), esperado)
print("Una copia: pesa 2 en X^0, 0 en X^(N/2) y 1 en el resto")

# Dos copias
for p in range(1, N):
    assert np.allclose(z**(N-p), -np.conj(z**p))
    for q in range(p+1, N):
        if N//2 in (p, q):
            continue
        igual, opuesto = peso([(p, 1), (q, 1)], N, n), peso([(p, 1), (q, -1)], N, n)
        if q == N-p:
            assert np.isclose(igual, 0) and np.isclose(opuesto, 4)
        else:
            assert np.isclose(igual, 2) and np.isclose(opuesto, 2)
print("Dos copias: pesan 2, salvo en p y N-p, que pesan 0 o 4 segun los signos")

# Todas las claves posibles con h=4
h = 4
pesos = [peso(list(zip(pos, signos)), N, n)
         for pos in combinations(range(N), h)
         for signos in product([1, -1], repeat=h)]
print(f"Promedio sobre las {len(pesos)} claves con h={h}: {np.mean(pesos):.4f}")
assert np.isclose(np.mean(pesos), h)

# h=4 con un par que se cancela
normal = peso([(1, 1), (2, 1), (3, 1), (4, 1)], N, n)
conPar = peso([(1, 1), (N-1, 1), (3, 1), (4, 1)], N, n)
print(f"Con un par que se cancela el cuadrado pasa de {normal:.0f} a {conPar:.0f}")
print(f"El borde se corre {np.log2(np.sqrt(normal/conPar)):.2f} bits")

import numpy as np

# Pruebo los promedios de coseno cuadrado que pongo en el apendice de la ley de un bit.
# Solo valen para las posiciones alineadas (multiplos de g), que son las que lee la decodificacion.

def potencias5(N, n):
    # 5^k mod 2N da el mismo angulo y mantiene el numero chico
    res = np.array([pow(5, k, 2*N) for k in range(n)])
    return 

def promedioCos2(N, n, j, p5):
    alfa = np.pi * p5 * j / N
    res = np.sum(np.cos(alfa)**2) / n
    return 

def probarAlineadas(N, n):
    g = N // (2*n)
    p5 = potencias5(N, n)
    for j in range(0, N, g):
        prom = promedioCos2(N, n, j, p5)
        if j == 0:
            assert np.isclose(prom, 1)      # kappa = raiz de 2
        elif j == N//2:
            assert np.isclose(prom, 0)      # kappa = 0
        else:
            assert np.isclose(prom, 1/2)    # kappa = 1


# Un ejemplo para ver los numeros
N = 64
n = 8
g = N // (2*n)
p5 = potencias5(N, n)
print(f"N={N}, n={n}, gap={g}")

jotas = [0, N//2, N//4, g, 3*g, 1]
nombres = ["0", "N/2", "N/4", "g", "3g", "1"]
for j, nombre in zip(jotas, nombres):
    prom = promedioCos2(N, n, j, p5)
    kappa = np.sqrt(2 * prom)
    nota = "" if j % g == 0 else "  (no alineada, no se lee)"
    print(f"  j={nombre:3s}: promedio={prom:.2f}  kappa={kappa:.2f}{nota}")

# Y ahora todas las alineadas
print()
# El ultimo es el del anillo grande, tarda un rato
for N, n in [(64, 8), (64, 16), (64, 32), (4096, 1024), (2**16, 2**15)]:
    probarAlineadas(N, n)
    print(f"N={N}, n={n}: ok")

import numpy as np

# Pruebo lo que digo en el apendice de la suma de rotaciones.
# Pongo una falla de tamaño 1 en X^j, hago las rotaciones y las sumas con el polinomio
# y miro que queda. La cuenta de los factores dos la uso solo para comparar.

def rotar(p, r):
    # X^i pasa a X^(i*5^r). Como X^N = -1, si el exponente se pasa de N cambia el signo
    N = len(p)
    e = np.arange(N) * pow(5, r, 2*N) % (2*N)
    res = np.zeros(N, dtype=int)
    res[e % N] = np.where(e < N, p, -p)
    return res

def falla(N, j):
    p = np.zeros(N, dtype=int)
    p[j] = 1
    return p

def sumaRotaciones(N, n, j, a=0):
    # la falla entra despues de a pasos, los anteriores no la ven
    p = falla(N, j)
    r = 2**a
    while r < n:
        p = p + rotar(p, r)
        r = 2*r
    return p

def factoresDos(j):
    v = 0
    while j % 2 == 0:
        j = j // 2
        v += 1
    return v


# 1) Los tres casos: que le hace una sola rotacion a X^j
def probarCasos(N):
    for j in range(1, N):
        v = factoresDos(j)
        r = 1
        while r < N//2:
            p = rotar(falla(N, j), r)
            if 2**(v+2) * r < N:
                assert p[j] == 0        # se fue a otra posicion
                assert factoresDos(int(np.nonzero(p)[0][0])) == v
            elif 2**(v+2) * r == N:
                assert p[j] == -1       # vuelve con el signo invertido
            else:
                assert p[j] == 1        # vuelve con el mismo signo
            r = 2*r


# 2) La suma completa, con la falla entrando despues de a pasos
def probarSuma(N, n):
    g = N // (2*n)
    pasos = int(np.log2(n))
    for a in range(pasos + 1):
        sobreviven = 0
        for j in range(N):
            p = sumaRotaciones(N, n, j, a)
            if j % g != 0:
                # no alineado: no se cancela y nunca llega a uno alineado
                assert np.any(p != 0)
                assert np.all(p[::g] == 0)
            elif j % (N // 2**(a+1)) == 0:
                # sobrevive en su lugar, multiplicada por n/2^a
                assert p[j] == n // 2**a
                assert np.count_nonzero(p) == 1
                sobreviven += 1
            else:
                assert np.all(p == 0)
        assert sobreviven == 2**(a+1)   # de las 2n alineadas, una fraccion 2^a/n


# Un ejemplo para ver los numeros
N = 64
n = 8
g = N // (2*n)
print(f"N={N}, n={n}, gap={g}")

for a in [0, 1, 2]:
    print(f"\nLa falla entra despues de {a} pasos")
    for j in [0, N//2, N//4, N//8, g, 1]:
        p = sumaRotaciones(N, n, j, a)
        pos = np.nonzero(p)[0]
        if len(pos) == 0:
            print(f"  j={j:2d}: se cancela")
        else:
            print(f"  j={j:2d}: queda en {pos.tolist()} con valores {p[pos].tolist()}")

# Y ahora todos los j y todos los a
print()
# El ultimo es el de la red, tarda unos segundos
for N, n in [(64, 8), (64, 16), (64, 32), (1024, 64), (4096, 1024)]:
    probarCasos(N)
    probarSuma(N, n)
    print(f"N={N}, n={n}: ok")

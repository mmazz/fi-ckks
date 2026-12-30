import numpy as np

# Pruebo lo de las clases de la propiedad del gap.
# La clase de una posicion j es j mod g, y la decodificacion solo lee la clase 0.
# Pongo una falla en X^j, le aplico cada operacion y miro en que clases quedo.

rng = np.random.default_rng(0)

def monomio(N, j):
    p = np.zeros(N, dtype=int)
    p[j] = 1
    return p

def multiplicar(a, b):
    # producto modulo X^N + 1: lo que se pasa de N vuelve con el signo cambiado
    N = len(a)
    c = np.convolve(a, b)
    c = np.append(c, np.zeros(2*N - len(c), dtype=int))
    res = c[:N] - c[N:]
    return  res

def rotar(p, r):
    # X^i pasa a X^(i*5^r)
    N = len(p)
    e = np.arange(N) * pow(5, r, 2*N) % (2*N)
    res = np.zeros(N, dtype=int)
    res[e % N] = np.where(e < N, p, -p)
    return res

def partialSum(p, n):
    # rotaciones de n, 2n, 4n, ... hasta N/4 slots, como al empezar el bootstrapping
    r = n
    while r < len(p)//2:
        p = p + rotar(p, r)
        r = 2*r
    return p

def clases(p, g):
    res = sorted(set((np.nonzero(p)[0] % g).tolist()))
    return res


def probar(N, n, mostrar=None):
    g = N // (2*n)
    pos = np.arange(N)
    denso = rng.integers(1, 10, N)              # coeficientes en todas las clases, como el ruido
    plano = np.where(pos % g == 0, denso, 0)    # texto plano codificado, solo clase 0

    for j in range(N):
        E = monomio(N, j)
        clase = j % g

        # producto por X^t: la clase pasa a ser j + t
        for t in range(N):
            assert clases(multiplicar(E, monomio(N, t)), g) == [(clase + t) % g]

        # producto por un texto plano codificado: la clase no cambia
        porPlano = multiplicar(E, plano)
        assert clases(porPlano, g) == [clase]

        # producto por un polinomio denso: llega a todas las clases, tambien a la 0
        porDenso = multiplicar(E, denso)
        assert clases(porDenso, g) == list(range(g))
        # y a la 0 llega solo por los u_t con t = -j mod g. Si los saco, no llega
        sinEsos = np.where((pos + j) % g == 0, 0, denso)
        assert 0 not in clases(multiplicar(E, sinEsos), g)

        # rotacion: alineada va a alineada y no alineada a no alineada
        for r in range(1, N//2):
            assert (clases(rotar(E, r), g) == [0]) == (clase == 0)

        # PartialSum: anula las no alineadas y multiplica por g las alineadas
        suma = partialSum(E, n)
        if clase == 0:
            assert np.array_equal(suma, g*E)
        else:
            assert np.all(suma == 0)

        if j == mostrar:
            print(f"N={N}, n={n}, g={g}. Falla en j={j}, clase {clase}")
            print("  por X^3:           clases", clases(multiplicar(E, monomio(N, 3)), g))
            print("  por texto plano:   clases", clases(porPlano, g))
            print("  por un denso:      clases", clases(porDenso, g))
            print("  rotada 1 slot:     clases", clases(rotar(E, 1), g))
            print("  despues de PartialSum:", "se anula" if not suma.any() else f"queda por {suma[j]}")

E = monomio(16, 3)
plano = np.array([5,0,0,0, 7,0,0,0, 2,0,0,0, 9,0,0,0])   # g = 4
print(E)
print(multiplicar(E, plano))

probar(64, 8, mostrar=6)
probar(64, 8, mostrar=8)
print()
for N, n in [(64, 4), (64, 8), (64, 16), (128, 8), (256, 32)]:
    probar(N, n)
    print(f"N={N}, n={n}, g={N//(2*n)}: ok")

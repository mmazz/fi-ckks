import numpy as np

# Pruebas del apendice de la suma de rotaciones

def exponenteDeDos(x):
    # cuantas veces se puede dividir x por 2, es el v de x = 2^v * impar
    v = 0
    while x % 2 == 0:
        x = x // 2
        v = v + 1
    return v


# ---------------------------------------------------------------
# Parte 1: 5^r - 1 es 4r por un impar

print("Rotaciones: 5^r - 1 = 4r * w, con w impar")
for i in range(10):
    r = 2**i
    val = 5**r - 1
    assert val % (4*r) == 0      # 4r lo divide justo
    w = val // (4*r)
    assert w % 2 == 1            # y lo que queda es impar
    if r <= 8:
        print(f"r={r}: 5^r - 1 = {val} = {4*r} * {w}")
    else:                        # quedan horrible en pantalla
        print(f"r={r}: ok")


# ---------------------------------------------------------------
# Parte 2: los tres casos del corrimiento j*(5^r - 1)
# El corrimiento es 2^(v+2)*r*w con w impar.
# Lo que decide es si 2^(v+2)*r es menor, igual o mayor que N

N = 64
jotas = [4, 8, 12, 20]
rotaciones = [1, 2, 4, 8]

def cuentas(j, r):
    corrimiento = j * (5**r - 1)
    v = exponenteDeDos(j)
    pot = 2**(v+2) * r           # la potencia de 2
    w = corrimiento // pot
    assert corrimiento == pot * w
    assert w % 2 == 1
    mu = corrimiento // N
    rho = corrimiento % N
    return pot, w, mu, rho

print()
print(f"Caso 1: 2^(v+2)*r < {N}. El resto no es cero, la copia cambia de lugar")
for j in jotas:
    for r in rotaciones:
        pot, w, mu, rho = cuentas(j, r)
        if pot < N:
            assert rho != 0
            print(f"  j={j} r={r}: 2^(v+2)*r={pot} w={w} mu={mu} rho={rho}")

print()
print(f"Caso 2: 2^(v+2)*r = {N}. Resto cero y mu impar, vuelve con el signo invertido y se cancela")
for j in jotas:
    for r in rotaciones:
        pot, w, mu, rho = cuentas(j, r)
        if pot == N:
            assert rho == 0
            assert mu % 2 == 1
            print(f"  j={j} r={r}: 2^(v+2)*r={pot} w={w} mu={mu} rho={rho}")

print()
print(f"Caso 3: 2^(v+2)*r > {N}. Resto cero y mu par, vuelve con el mismo signo y se duplica")
for j in jotas:
    for r in rotaciones:
        pot, w, mu, rho = cuentas(j, r)
        if pot > N:
            assert rho == 0
            assert mu % 2 == 0
            print(f"  j={j} r={r}: 2^(v+2)*r={pot} w={w} mu={mu} rho={rho}")


# ---------------------------------------------------------------
# Parte 3: la suma completa
# Pongo una falla de tamaño 1 en X^j, hago las rotaciones y las sumas con el polinomio
# y miro que queda. Aca no uso nada de las cuentas de arriba

def rotar(p, r):
    # X^i pasa a X^(i*5^r). Como X^N = -1, si el exponente se pasa de N cambia el signo
    N = len(p)
    cinco = pow(5, r, 2*N)       # 5^r mod 2N, da lo mismo y es mas chico
    res = np.zeros(N, dtype=int)
    for i in range(N):
        if p[i] != 0:
            e = (i * cinco) % (2*N)
            if e < N:
                res[e] = p[i]
            else:
                res[e - N] = -p[i]
    return res

def sumaRotaciones(N, n, j, a):
    # la falla entra despues de a pasos, las rotaciones anteriores no la ven
    p = np.zeros(N, dtype=int)
    p[j] = 1
    r = 2**a
    while r < n:
        p = p + rotar(p, r)
        r = 2*r
    return p

def probarSuma(N, n):
    g = N // (2*n)
    pasos = exponenteDeDos(n)    # n = 2^pasos
    for a in range(pasos + 1):
        sobreviven = 0
        for j in range(N):
            p = sumaRotaciones(N, n, j, a)
            distintos = np.count_nonzero(p)
            if j % g != 0:
                # no alineado: no se cancela y nunca llega a uno alineado
                assert distintos > 0
                for k in range(0, N, g):
                    assert p[k] == 0
            elif j % (N // 2**(a+1)) == 0:
                # sobrevive en su lugar, multiplicada por n/2^a
                assert distintos == 1
                assert p[j] == n // 2**a
                sobreviven = sobreviven + 1
            else:
                assert distintos == 0
        # de las 2n alineadas sobrevive una fraccion 2^a/n
        assert sobreviven == 2**(a+1)


# Un ejemplo para ver los numeros
n = 8
g = N // (2*n)
print()
print(f"N={N}, n={n}, gap={g}")
for a in range(3):
    print(f"La falla entra despues de {a} pasos")
    for j in [0, N//2, N//4, N//8, g, 1]:
        p = sumaRotaciones(N, n, j, a)
        if np.count_nonzero(p) == 0:
            print(f"  j={j}: se cancela")
        else:
            print(f"  j={j}: queda en")
            for i in range(N):
                if p[i] != 0:
                    print(f"      X^{i} con valor {p[i]}")

# Y ahora todos los j y todos los a
print()
probarSuma(64, 8)
print("N=64, n=8: ok")
probarSuma(64, 16)
print("N=64, n=16: ok")
probarSuma(64, 32)
print("N=64, n=32: ok")
probarSuma(256, 32)
print("N=256, n=32: ok")

# El tamaño de la red. Da ok pero tarda un minuto, por eso lo dejo comentado
# probarSuma(4096, 1024)
# print("N=4096, n=1024: ok")

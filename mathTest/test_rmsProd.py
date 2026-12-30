import numpy as np

# Pruebo lo de "Si la falla queda multiplicada".
# La falla cae en x y despues se multiplica por u. La salida es z = x*u + w, con w lo que se suma
# despues (casi siempre 0). En un pipeline largo, u es el producto de todo lo que multiplico a la falla.
# Comparo desde que bit se ve la falla:
#   real:    multiplico el error por u, slot a slot, y calculo E (mediana, minimo y maximo sobre los j)
#   formula: la ley de un bit con rms(z)/rms(u) en lugar de rms(z)
#   solo x:  como si el producto no estuviera, con rms(x)

logDelta = 40
N = 64
n = 32
g = N // (2*n)
jotas = [j for j in range(g, N, g) if j != N//2]

# error en cada slot de una falla de tamaño 1 en X^j, una fila por cada j
cosenos = np.array([[np.cos(np.pi * pow(5, k, 2*N) * j / N) for k in range(n)] for j in jotas])

def rms(v):
    return np.sqrt(np.mean(v**2))

def bordesReales(u, z):
    # E = 2^b/Delta * E1, con E1 el error de una falla de tamaño 1. Despejo b con E = 10^-2
    E1 = np.linalg.norm(cosenos * u, axis=1) / np.linalg.norm(z)
    return logDelta + np.log2(1e-2 / E1)

def bordeFormula(r):
    return logDelta + np.log2(np.sqrt(2) * 1e-2 * r)

def sortear(a, b):
    return np.random.uniform(a, b, n)

def probar(nombre, casos):
    # promedio sobre varios vectores sorteados
    filas = []
    for x, u, w in casos:
        z = x * u + w
        b = bordesReales(u, z)
        filas.append([rms(x), rms(u), rms(z), np.median(b), b.min(), b.max(),
                      bordeFormula(rms(z) / rms(u)), bordeFormula(rms(x))])
    m = np.mean(filas, axis=0)
    print(f"{nombre:26s} {m[0]:7.2f} {m[1]:7.2f} {m[2]:7.2f} | "
          f"{m[3]:6.2f} ({m[4]:.2f} a {m[5]:.2f}) | {m[6]:7.2f} | {m[7]:6.2f}")


np.random.seed(0)
veces = 500
print(f"logDelta={logDelta}, N={N}, n={n}. Bordes sin redondear, el primer bit visible es el entero que sigue\n")
print(f"{'':26s} {'rms(x)':>7s} {'rms(u)':>7s} {'rms(z)':>7s} | {'real (min a max)':^23s} | formula | solo x")

# x y u independientes, con distintos intervalos
for ix, iu in [((-1, 1), (-1, 1)), ((-1, 1), (0, 1)), ((-1, 1), (1, 2)),
               ((-1, 1), (512, 1024)), ((1, 2), (-1, 1)), ((512, 1024), (-1, 1))]:
    probar(f"x {ix}, u {iu}", [(sortear(*ix), sortear(*iu), 0) for _ in range(veces)])

# el mismo vector varias veces, como en las campañas. Aca x y u no son independientes
for R in [1, 2, 3, 5, 10, 20]:
    equis = [sortear(-1, 1) for _ in range(veces)]
    probar(f"z = x^{R+1}, x (-1, 1)", [(x, x**R, 0) for x in equis])

# pipelines mas largos, con x en (-1, 1)
def productos(cuantos, a, b):
    return np.prod([sortear(a, b) for _ in range(cuantos)], axis=0)

probar("x por 5 en (-1, 1)", [(sortear(-1, 1), productos(5, -1, 1), 0) for _ in range(veces)])
probar("x por 10 en (0.5, 1.5)", [(sortear(-1, 1), productos(10, 0.5, 1.5), 0) for _ in range(veces)])

# (x*u1 + w1)*u2 + w2: a la falla la multiplican u1 y u2, las sumas solo cambian la salida
casos = []
for _ in range(veces):
    x, u1, u2, w1, w2 = [sortear(-1, 1) for _ in range(5)]
    casos.append((x, u1*u2, w1*u2 + w2))
probar("(x*u1 + w1)*u2 + w2", casos)

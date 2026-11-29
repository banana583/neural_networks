"""ЛР 6а: проверка формул самовнимания и вычисление якобиана softmax."""
from pathlib import Path
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def softmax(z):
    """Softmax по столбцам с защитой от переполнения."""
    e = np.exp(z - np.max(z, axis=0, keepdims=True))
    return e / np.sum(e, axis=0, keepdims=True)


def self_attention(x, w, b):
    """Столбцы X — входные векторы; без позиционного кодирования."""
    v, k, q = [wi @ x + bi[:, None] for wi, bi in zip(w, b)]
    attention = softmax(k.T @ q / np.sqrt(x.shape[0]))
    return v @ attention, attention


def softmax_jacobian(z):
    y = softmax(z)
    jac = -np.outer(y, y)
    # Вместо y[i]*(1-y[i]) суммируем остальные вероятности:
    # при y[i] ≈ 1 вычитание из единицы теряет точность.
    for i in range(len(y)):
        jac[i, i] = y[i] * np.sum(np.delete(y, i))
    return y, jac


def main():
    RESULTS.mkdir(exist_ok=True)
    # Задача 1: иллюстрация общих формул на примере D=3, N=4.
    d, n = 3, 4
    print("Задача 1")
    print("Параметры V, K, Q:", 3 * (d * d + d))
    print("Элементы матрицы внимания:", n * n, "(обучаемых параметров: 0)")
    print("Параметры MLP (скрытый слой DN):", 2 * ((d*n)**2 + d*n))

    # Задача 2: численная проверка равенства Sa(XP) = Sa(X)P.
    rng = np.random.default_rng(42)
    x = rng.normal(size=(d, n))
    w = rng.normal(size=(3, d, d))
    b = rng.normal(size=(3, d))
    p = np.array([[0, 0, 1, 0], [1, 0, 0, 0],
                  [0, 0, 0, 1], [0, 1, 0, 0]])
    sa, a = self_attention(x, w, b)
    sa_p, a_p = self_attention(x @ p, w, b)
    err = np.max(np.abs(sa_p - sa @ p))
    err_a = np.max(np.abs(a_p - p.T @ a @ p))
    print("\nЗадача 2")
    print(f"max|Sa(XP) - Sa(X)P| = {err:.3e}")
    print(f"max|A(XP) - P^T A(X)P| = {err_a:.3e}")
    assert np.allclose(sa_p, sa @ p, atol=1e-12, rtol=0)
    assert np.allclose(a_p, p.T @ a @ p, atol=1e-12, rtol=0)

    # Задача 3: все 25 производных.
    z = np.array([-3., 1., 100., 5., -1.])
    y, jac = softmax_jacobian(z)
    print("\nЗадача 3")
    print("y =", np.array2string(y, precision=9, suppress_small=False))
    print("Якобиан (i — строка, j — столбец):")
    print(np.array2string(jac, precision=9, suppress_small=False))
    assert np.all(np.isfinite(jac))
    assert jac[2, 2] > 0
    assert np.max(np.abs(jac.sum(axis=0))) < 1e-55
    np.savetxt(RESULTS / "softmax.csv", np.column_stack((z, y)), delimiter=",",
               header="z,y", comments="", fmt="%.12e")
    np.savetxt(RESULTS / "jacobian.csv", jac, delimiter=",",
               header="z1,z2,z3,z4,z5", comments="", fmt="%.12e")


if __name__ == "__main__":
    main()

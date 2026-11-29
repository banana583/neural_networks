"""ЛР 6b. Минимизация функции и обучение трёх моделей численным градиентом."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"
X = np.array([.03, .19, .34, .46, .78, .81, 1.08, 1.18, 1.39, 1.60, 1.65, 1.90])
Y = np.array([.67, .85, 1.05, 1.00, 1.40, 1.50, 1.30, 1.54, 1.55, 1.68, 1.73, 1.60])
N = len(X)
SEED = 42
EPOCHS = 1800
BATCHES = (1, 3, 6)
LAMBDAS = (0., .1)
NAMES = {"linear": "Линейная", "quadratic": "Квадратичная", "relu": "ReLU"}
# Начальные параметры одинаковы для всех оптимизаторов и штрафов.
INITIAL = {"linear": np.array([.2, .5]), "quadratic": np.array([.1, .2, .5]),
           "relu": np.array([.8, .15, .9, -1.0, .8, -.4, .5])}
# ReLU: w11, b11, w12, b12, w21, w22, b21.
WEIGHTS = {"linear": [0], "quadratic": [0, 1], "relu": [0, 2, 4, 5]}
LR = {"GD": .012, "SGD": .008, "Nesterov": .012, "Adam": .015}


def f(z):
    return 1 - .5 * np.exp(-10 * (z - .65)**2) - .45 * np.exp(-50 * (z - .35)**2)


def golden_section(fun, a, b, tol=1e-10):
    """Золотое сечение на интервале, содержащем один локальный минимум."""
    r = (np.sqrt(5) - 1) / 2
    c, d = b - r*(b-a), a + r*(b-a)
    fc, fd = fun(c), fun(d)
    steps = 0
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - r*(b-a)
            fc = fun(c)
        else:
            a, c, fc = c, d, fd
            d = a + r*(b-a)
            fd = fun(d)
        steps += 1
    z = (a+b)/2
    return z, float(fun(z)), steps


def task1():
    # За пределами [0.35, 0.65] производная имеет постоянный знак.
    # Внутри проверяем все впадины по густой сетке, а не весь интервал
    # одним запуском золотого сечения (функция не обязательно унимодальна).
    grid = np.linspace(.35, .65, 3001)
    vals = f(grid)
    minima = [golden_section(f, grid[i-1], grid[i+1])
              for i in range(1, len(grid)-1)
              if vals[i] <= vals[i-1] and vals[i] <= vals[i+1]]
    # Уравнение f'(z)=0 равносильно log R(t)=0, t=z-0.35.
    # log R имеет два экстремума; оба положительны, поэтому нуль один.
    # Производная log R пропорциональна 0.3-1.8t-18t²+80t³.
    roots = np.roots([80., -18., -1.8, .3])
    interior = sorted(r.real for r in roots if abs(r.imag) < 1e-10 and 0 < r.real < .3)
    log_r = [np.log(4.5*t/(.3-t)) - 50*t*t + 10*(.3-t)**2 for t in interior]
    assert len(interior) == 2 and min(log_r) > 0 and len(minima) == 1
    candidates = minima + [(.35, float(f(.35)), 0), (.65, float(f(.65)), 0)]
    best = min(candidates, key=lambda item: item[1])
    print("Задача 1: локальные минимумы (z, f(z), итерации):", minima)
    print(f"Глобальный минимум: z = {best[0]:.8f}; f(z) = {best[1]:.10f}")
    z = np.linspace(0, 1, 1200)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(z, f(z), label="f(z)")
    for zm, fm, _ in minima:
        ax.scatter(zm, fm, color="tab:red", zorder=3)
        ax.annotate(f"({zm:.4f}; {fm:.4f})", (zm, fm), xytext=(8, 12),
                    textcoords="offset points", fontsize=9)
    ax.set(xlabel="z", ylabel="f(z)", title="Задача 1. Поиск минимума")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(RESULTS / "task1_minimum.png", dpi=160)
    plt.close(fig)
    return best, minima


def predict(model, p, x):
    if model == "linear":
        return p[..., 0, None]*x + p[..., 1, None]
    if model == "quadratic":
        return p[..., 0, None]*x*x + p[..., 1, None]*x + p[..., 2, None]
    w11, b11, w12, b12, w21, w22, b21 = np.moveaxis(p, -1, 0)[..., None]
    return np.maximum(0., w21*np.maximum(0., w11*x+b11)
                      + w22*np.maximum(0., w12*x+b12) + b21)


def sse(model, p, x=X, y=Y):
    return float(np.sum((y - predict(model, p, x))**2))


def weight_norm2(model, p):
    return float(np.sum(p[WEIGHTS[model]]**2))


def loss(model, p, x, y, lam):
    # N / |batch| делает оценку градиента сопоставимой с полным SSE.
    return N / len(x) * sse(model, p, x, y) + lam * weight_norm2(model, p)


def gradient(model, p, x, y, lam):
    """Центральные конечные разности для каждого параметра."""
    h = 1e-5 * np.maximum(1., np.abs(p))
    # Одновременно вычисляем J для всех пар возмущений параметров.
    offsets = np.diag(h)
    points = np.concatenate((p+offsets, p-offsets), axis=0)
    errors = N / len(x) * np.sum((y - predict(model, points, x))**2, axis=-1)
    penalties = lam * np.sum(points[:, WEIGHTS[model]]**2, axis=-1)
    values = errors + penalties
    return (values[:len(p)] - values[len(p):]) / (2*h)


def train(model, method, batch, lam):
    p = INITIAL[model].copy()
    m, v = np.zeros_like(p), np.zeros_like(p)
    rng = np.random.default_rng(SEED)
    t = 0
    history = [loss(model, p, X, Y, lam)]
    for epoch in range(EPOCHS):
        # Одна эпоха: каждый объект используется ровно один раз.
        order = np.arange(N) if method == "GD" else rng.permutation(N)
        lr = LR[method] if method == "GD" else LR[method] / (1 + epoch / 200)
        for start in range(0, N, batch):
            ix = order[start:start+batch]
            x, y = X[ix], Y[ix]
            t += 1
            if method == "Nesterov":
                g = gradient(model, p-lr*.9*m, x, y, lam)
                m = .9*m + .1*g
                p -= lr*m
            elif method == "Adam":
                g = gradient(model, p, x, y, lam)
                m = .9*m + .1*g
                v = .999*v + .001*g*g
                mh, vh = m/(1-.9**t), v/(1-.999**t)
                p -= lr * mh/(np.sqrt(vh)+1e-8)
            else:
                p -= lr * gradient(model, p, x, y, lam)
        history.append(loss(model, p, X, Y, lam))
        if not np.all(np.isfinite(p)):
            raise FloatingPointError(f"{model} {method} {batch}: divergence")
    return p, np.asarray(history), t


def plot_group(records, lam, method, filename):
    xx = np.linspace(0., 2., 400)
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2), sharey=True)
    for ax, (model, name) in zip(axes, NAMES.items()):
        ax.scatter(X, Y, color="black", s=16, label="Выборка")
        for record in records:
            if record["lambda"] != lam or record["method"] != method or record["model"] != model:
                continue
            ax.plot(xx, predict(model, record["parameters"], xx),
                    label=f"b={record['batch']}, SSE={record['sse']:.4f}")
        ax.set(title=name, xlabel="x")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("y")
    fig.suptitle(f"{method}, λ={lam:g}")
    fig.tight_layout()
    fig.savefig(RESULTS / filename, dpi=160)
    plt.close(fig)


def plot_comparison(records, lam):
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2))
    for ax, (model, name) in zip(axes, NAMES.items()):
        for r in records:
            if r["model"] == model and r["lambda"] == lam and (
                    r["method"] == "GD" or r["batch"] == 3):
                ax.plot(np.arange(EPOCHS+1), r["history"], label=r["method"], lw=1)
        ax.set(title=name, xlabel="Эпоха", yscale="log")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Полная функция потерь")
    fig.suptitle(f"Сравнение сходимости, λ={lam:g} (минибатч 3)")
    fig.tight_layout()
    fig.savefig(RESULTS / f"convergence_lambda_{lam:g}.png", dpi=160)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    best, minima = task1()
    with (RESULTS / "minima.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["z", "f_z", "iterations", "global_minimum"])
        for z, value, steps in minima:
            writer.writerow([z, value, steps, z == best[0]])
    records = []
    experiments = [("GD", N)] + [(method, b) for method in ("SGD", "Nesterov", "Adam")
                                 for b in BATCHES]
    for lam in LAMBDAS:
        for model in NAMES:
            for method, batch in experiments:
                p, history, updates = train(model, method, batch, lam)
                error = sse(model, p)
                norm2 = weight_norm2(model, p)
                r = {"lambda": lam, "model": model, "method": method, "batch": batch,
                     "epochs": EPOCHS, "updates": updates, "sse": error,
                     "rmse": np.sqrt(error/N), "weight_norm2": norm2,
                     "objective": error+lam*norm2, "parameters": p, "history": history}
                records.append(r)
                print(f"λ={lam:g} {model:9s} {method:8s} b={batch:2d} "
                      f"SSE={error:.6f} J={r['objective']:.6f} ||w||²={norm2:.6f}", flush=True)
    fields = ["lambda", "model", "method", "batch", "epochs", "updates", "sse",
              "rmse", "weight_norm2", "objective", "parameters"]
    with (RESULTS / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for r in records:
            row = {k: r[k] for k in fields}
            row["parameters"] = ";".join(f"{a:.12g}" for a in r["parameters"])
            writer.writerow(row)
    with (RESULTS / "history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["lambda", "model", "method", "batch", "epoch", "objective"])
        for r in records:
            for epoch, obj in enumerate(r["history"]):
                writer.writerow([r["lambda"], r["model"], r["method"], r["batch"], epoch, obj])
    for lam in LAMBDAS:
        for method in ("GD", "SGD", "Nesterov", "Adam"):
            plot_group(records, lam, method, f"{method.lower()}_lambda_{lam:g}.png")
        plot_comparison(records, lam)
    # Независимая проверка решения полиномиальных моделей методом МНК.
    for model, design in [("linear", np.column_stack((X, np.ones(N)))),
                          ("quadratic", np.column_stack((X**2, X, np.ones(N))))]:
        for lam in LAMBDAS:
            penalty = np.diag([1.]*(design.shape[1]-1) + [0.])
            p_exact = np.linalg.solve(design.T @ design + lam*penalty, design.T @ Y)
            exact = loss(model, p_exact, X, Y, lam)
            r = next(r for r in records if r["model"] == model and r["method"] == "GD"
                     and r["lambda"] == lam)
            print(f"Проверка МНК: {model}, λ={lam:g}, J*={exact:.8f}, "
                  f"J_GD-J*={r['objective']-exact:.3e}")
            assert abs(r["objective"]-exact) < 1e-4


if __name__ == "__main__":
    main()

"""Лабораторная работа 4: двухслойный перцептрон для logP."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
WIDTHS = (2, 4, 8, 16, 32)
EPS = 0.02
DELTA = 0.001
MAX_ITER = 20000
DECAY = 5000
SEED = 42


def predict(X, params):
    W1, b1, W2, b2 = params
    return np.maximum(X @ W1 + b1, 0) @ W2 + b2[0]


def loss_and_grad(X, y, params):
    W1, b1, W2, b2 = params
    z = X @ W1 + b1
    h = np.maximum(z, 0)
    error = h @ W2 + b2[0] - y
    # Производные средней квадратичной ошибки по всем весам и смещениям.
    d = (2.0 / len(y)) * error
    dh = d[:, None] * W2[None, :] * (z > 0)
    grads = (X.T @ dh, dh.sum(axis=0), h.T @ d, np.array([d.sum()]))
    return np.mean(error ** 2), grads


def initial_params(n_features, width, y):
    rng = np.random.default_rng(SEED)
    W1 = rng.normal(0, np.sqrt(2 / n_features), (n_features, width))
    b1 = np.zeros(width)
    W2 = rng.normal(0, np.sqrt(1 / width), width)
    b2 = np.array([y.mean()])
    return W1, b1, W2, b2


def train_manual(X, y, width, decreasing=False):
    params = initial_params(X.shape[1], width, y)
    history = []
    for step in range(MAX_ITER + 1):
        loss, grads = loss_and_grad(X, y, params)
        norm = np.sqrt(sum(np.sum(g ** 2) for g in grads))
        if not np.isfinite(loss) or not np.isfinite(norm):
            raise FloatingPointError("Градиентный спуск разошёлся")
        if step % 100 == 0 or norm <= DELTA or step == MAX_ITER:
            history.append((step, loss, norm))
        if norm <= DELTA or step == MAX_ITER:
            return params, step, norm, norm <= DELTA, np.array(history)
        eta = EPS / (1 + step / DECAY) if decreasing else EPS
        params = tuple(p - eta * g for p, g in zip(params, grads))


def train_sklearn(X, y, width):
    model = MLPRegressor(hidden_layer_sizes=(width,), activation="relu",
                         solver="lbfgs", alpha=0.0, max_iter=MAX_ITER,
                         max_fun=50000, tol=1e-7, random_state=SEED)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, converged


def metrics(y, y_pred):
    mse = np.mean((y - y_pred) ** 2)
    r2 = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return np.sqrt(mse), r2


def gradient_check(X, y):
    """Проверка аналитических производных центральными разностями."""
    params = initial_params(X.shape[1], 4, y)
    _, grads = loss_and_grad(X, y, params)
    max_error = 0.0
    h = 1e-6
    for p, g in zip(params, grads):
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + h
            lp = loss_and_grad(X, y, params)[0]
            p[idx] = old - h
            lm = loss_and_grad(X, y, params)[0]
            p[idx] = old
            max_error = max(max_error, abs((lp - lm) / (2 * h) - g[idx]))
    if max_error > 1e-5:
        raise AssertionError(f"Ошибка проверки градиента: {max_error}")
    return max_error


def main():
    df = pd.read_csv(BASE / "lipo.csv")
    features = [c for c in df.columns if c not in ("Вещество", "logP")]
    X_raw = df[features].to_numpy(dtype=float)
    y = df["logP"].to_numpy(dtype=float)
    if len(features) != 24 or not np.isfinite(X_raw).all() or not np.isfinite(y).all():
        raise ValueError("Ожидаются 24 числовых дескриптора и logP без пропусков")
    output = BASE / "results"
    output.mkdir(exist_ok=True)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    print(f"Исходная выборка: {df.shape}")
    # Вещества с одинаковыми дескрипторами могут иметь разные logP.
    grouped = df.groupby(features)["logP"]
    identical_groups = (grouped.size() > 1).sum()
    lower_bound = np.sqrt(np.mean((y - grouped.transform("mean").to_numpy()) ** 2))
    print(f"Групп одинаковых дескрипторов: {identical_groups}; "
          f"нижняя граница RMSE: {lower_bound:.6f}")
    print(f"Проверка градиента: {gradient_check(X, y):.2e}")
    print(f"epsilon={EPS}; delta={DELTA}; max_iter={MAX_ITER}; seed={SEED}")
    # Полная выборка для сравнения с результатами ЛР3.
    rows = []
    params_by_model = {}
    predictions = {"Вещество": df["Вещество"], "logP": y}
    histories = {}
    linear = LinearRegression().fit(X, y)
    y_lin = linear.predict(X)
    predictions["linear"] = y_lin
    rmse, r2 = metrics(y, y_lin)
    rows.append(dict(method="linear", width=0, iterations=0, converged=True,
                     grad_norm=np.nan, rmse=rmse, r2=r2))
    arrays = {"mean": scaler.mean_, "scale": scaler.scale_,
              "features": np.array(features)}
    for width in WIDTHS:
        for method in ("constant", "decay"):
            params, steps, norm, converged, history = train_manual(
                X, y, width, method == "decay")
            yp = predict(X, params)
            rmse, r2 = metrics(y, yp)
            rows.append(dict(method=method, width=width, iterations=steps,
                             converged=converged, grad_norm=norm, rmse=rmse, r2=r2))
            predictions[f"{method}_{width}"] = yp
            histories[method, width] = history
            params_by_model[method, width] = params
            for name, value in zip(("W1", "b1", "W2", "b2"), params):
                arrays[f"{method}_{width}_{name}"] = value
            print(f"{method:8s} {width:2d}: iter={steps:5d}, "
                  f"norm={norm:.6f}, converged={converged}, "
                  f"RMSE={rmse:.6f}, R2={r2:.6f}", flush=True)
        model, converged = train_sklearn(X, y, width)
        yp = model.predict(X)
        rmse, r2 = metrics(y, yp)
        rows.append(dict(method="sklearn", width=width, iterations=model.n_iter_,
                         converged=converged, grad_norm=np.nan, rmse=rmse, r2=r2))
        predictions[f"sklearn_{width}"] = yp
        for name, value in zip(("W1", "b1", "W2", "b2"),
                               (model.coefs_[0], model.intercepts_[0],
                                model.coefs_[1].ravel(), model.intercepts_[1])):
            arrays[f"sklearn_{width}_{name}"] = value
        print(f"sklearn  {width:2d}: iter={model.n_iter_:5d}, "
              f"converged={converged}, RMSE={rmse:.6f}, R2={r2:.6f}", flush=True)

    # Пятикратная перекрёстная проверка; масштабирование только на обучении.
    # Одни и те же разбиения для каждой модели.
    cv_preds = {(r["method"], r["width"]): np.empty_like(y) for r in rows}
    for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X_raw), 1):
        sc = StandardScaler().fit(X_raw[tr])
        Xt, Xv = sc.transform(X_raw[tr]), sc.transform(X_raw[te])
        yt = y[tr]
        cv_preds["linear", 0][te] = LinearRegression().fit(Xt, yt).predict(Xv)
        for width in WIDTHS:
            for method in ("constant", "decay"):
                params, _, _, _, _ = train_manual(Xt, yt, width, method == "decay")
                cv_preds[method, width][te] = predict(Xv, params)
            model, _ = train_sklearn(Xt, yt, width)
            cv_preds["sklearn", width][te] = model.predict(Xv)
        print(f"Перекрёстная проверка: {fold}/5", flush=True)
    for r in rows:
        r["cv_rmse"], r["cv_r2"] = metrics(y, cv_preds[r["method"], r["width"]])
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "metrics.csv", index=False)
    print(summary.to_string(index=False))
    pd.DataFrame(predictions).to_csv(output / "predictions.csv", index=False)
    pd.DataFrame({"Вещество": df["Вещество"], "logP": y,
                  **{f"{m}_{w}": pred for (m, w), pred in cv_preds.items()}}
                 ).to_csv(output / "cv_predictions.csv", index=False)
    np.savez(output / "weights.npz", **arrays)
    # Вклад признаков: средняя абсолютная локальная производная logP
    # по стандартизированному x, сравниваемая для разных единиц измерения.
    # Анализируем ручную модель с минимальной CV-RMSE.
    best = summary[summary.method.isin(["constant", "decay"])].sort_values("cv_rmse").iloc[0]
    key = (best.method, int(best.width))
    W1, b1, W2, b2 = params_by_model[key]
    derivatives = ((X @ W1 + b1 > 0) * W2) @ W1.T
    importance = pd.DataFrame({
        "feature": features,
        "mean_abs_derivative": np.abs(derivatives).mean(axis=0),
        "mean_derivative": derivatives.mean(axis=0),
    }).sort_values("mean_abs_derivative", ascending=False)
    importance.to_csv(output / "importance.csv", index=False)
    print(f"Модель для анализа вклада: {key}")
    print(importance.to_string(index=False))
    # Графики
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, method, title in zip(axs, ("constant", "decay"),
                                  ("Постоянный шаг", "Уменьшающийся шаг")):
        for width in WIDTHS:
            h = histories[method, width]
            ax.semilogy(h[:, 0], np.maximum(h[:, 1], 1e-15), label=f"{width} нейр.")
        ax.set(xlabel="Итерация", ylabel="MSE", title=title)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=180)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in zip(axs, ("rmse", "cv_rmse"),
                                 ("На полной выборке", "Перекрёстная проверка (5 блоков)")):
        for method, label in (("constant", "Постоянный шаг"), ("decay", "Уменьшающийся шаг"),
                              ("sklearn", "scikit-learn")):
            subset = summary[summary.method == method]
            ax.plot(subset.width, subset[metric], marker="o", label=label)
        ax.axhline(summary.loc[summary.method == "linear", metric].iloc[0],
                   color="black", ls="--", label="Линейная регрессия")
        ax.set(xlabel="Нейронов в скрытом слое", ylabel="RMSE", title=title, xticks=WIDTHS)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=180)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, yp, title in [(axs[0], predictions[f"{key[0]}_{key[1]}"], "Полная выборка"),
                          (axs[1], cv_preds[key], "Перекрёстная проверка")]:
        lo, hi = min(y.min(), yp.min()), max(y.max(), yp.max())
        ax.scatter(y, yp, s=20, alpha=.75)
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set(xlabel="Экспериментальный log P", ylabel="Расчётный log P", title=title)
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(output / "predictions.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5.4))
    imp = importance.iloc[::-1]
    ax.barh(imp.feature, imp.mean_abs_derivative, color="#4575a9")
    ax.set(xlabel="Среднее абсолютное значение производной", ylabel="Дескриптор")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(output / "importance.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

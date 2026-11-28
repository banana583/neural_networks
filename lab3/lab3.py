"""ЛР №3: множественная линейная регрессия методом наименьших квадратов."""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FEATURES = [
    "RNH2", "R2NH", "R3N", "ROPO3", "ROH", "RCHO", "RCOR", "RCOOH",
    "RCOOR", "ROR", "RSO2NR", "RSR", "RF", "RCl", "RBr", "RSO2R",
    "C", "RINGS", "AROMATIC", "HBA1", "HBA2", "HBD", "PSA", "MR"
]
TARGET_NAMES = {
    "logp", "logpn", "logpexptl", "logpnexptl", "logpexp", "logpexperimental",
    "explogp", "experimentallogp", "logpobs", "logpmeasured", "lnp", "y",
    "logpexperimentalvalue", "logpnliterature", "logpnlit"
}


def matmul(a, b):
    """Матричное умножение без проблемного BLAS-пути NumPy на Apple Silicon."""
    if a.ndim == 2 and b.ndim == 2:
        result = np.einsum("ik,kj->ij", a, b, optimize=False)
    elif a.ndim == 2 and b.ndim == 1:
        result = np.einsum("ij,j->i", a, b, optimize=False)
    elif a.ndim == 1 and b.ndim == 1:
        result = np.sum(a * b)
    else:
        raise ValueError("Неожиданная размерность матриц.")
    if not np.all(np.isfinite(result)):
        raise ValueError("При матричном умножении получены NaN или inf.")
    return result


def normalize(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def load_data(path, target=None):
    """Читаем CSV; ожидаем 24 именованных регрессора и измеренный log P."""
    data = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    names = {}
    for col in data.columns:
        names.setdefault(normalize(col), []).append(col)

    missing = [f for f in FEATURES if normalize(f) not in names]
    if missing:
        raise ValueError("Не найдены регрессоры: " + ", ".join(missing)
                         + ". Столбцы файла: " + str(list(data.columns)))
    if any(len(names[normalize(f)]) != 1 for f in FEATURES):
        raise ValueError("Неоднозначные имена регрессоров.")

    feature_cols = [names[normalize(f)][0] for f in FEATURES]
    if target is not None:
        if target not in data.columns or target in feature_cols:
            raise ValueError("Некорректный столбец --target: " + target)
        target_col = target
    else:
        candidates = [col for col in data.columns
                      if normalize(col) in TARGET_NAMES and col not in feature_cols]
        if len(candidates) != 1:
            raise ValueError("Не удалось однозначно определить измеренный log P. "
                             "Укажите --target 'имя столбца'. Столбцы: "
                             + str(list(data.columns)))
        target_col = candidates[0]

    numeric = data[feature_cols + [target_col]].copy()
    for col in numeric:
        numeric[col] = pd.to_numeric(
            numeric[col].astype(str).str.strip().str.replace(",", ".", regex=False),
            errors="coerce"
        )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        bad = numeric.columns[~np.isfinite(numeric.to_numpy(dtype=float)).all(axis=0)]
        raise ValueError("Пропуски или нечисловые значения: " + ", ".join(bad)
                         + ". Исправьте исходные данные; строки не удаляются автоматически.")

    x = numeric[feature_cols].to_numpy(dtype=float)
    y = numeric[target_col].to_numpy(dtype=float)
    # Единичный столбец нужен для свободного члена b0.
    X = np.column_stack((np.ones(len(y)), x))
    return data, x, X, y, target_col


def fit_ols(X, y, confidence=0.95):
    """МНК: b = X⁺y; при полном ранге X⁺ = (XᵀX)⁻¹Xᵀ (лекция, стр. 17)."""
    n, K = X.shape
    if n <= K:
        raise ValueError("Число наблюдений должно быть больше числа параметров K=25.")
    if np.ptp(y) == 0:
        raise ValueError("Целевая переменная постоянна; R² не определён.")

    # SVD даёт устойчивое решение МНК без формирования плохо обусловленной XᵀX.
    U, singular, Vt = np.linalg.svd(X, full_matrices=False)
    tol = np.finfo(float).eps * max(X.shape) * singular[0]
    keep = singular > tol
    rank = int(keep.sum())
    X_plus = matmul(Vt[keep].T / singular[keep], U[:, keep].T)
    b = matmul(X_plus, y)

    # Пункты 3–5: прогноз, остатки, дисперсия, стандартная ошибка, R².
    y_hat = matmul(X, b)
    e = y - y_hat
    SSR = float(matmul(e, e))
    TSS = float(matmul(y - y.mean(), y - y.mean()))
    df = n - rank  # При полном ранге: n - K, K = 25.
    s2 = SSR / df
    s = np.sqrt(s2)
    R2 = 1 - SSR / TSS
    R2_adj = 1 - (1 - R2) * (n - 1) / df
    RMSE = np.sqrt(SSR / n)

    # Пункт 6: Cov(b) = s² (XᵀX)⁻¹; X⁺ (X⁺)ᵀ = (XᵀX)⁻¹ при полном ранге.
    cov = s2 * (matmul(X_plus, X_plus.T))
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    t_crit = stats.t.ppf((1 + confidence) / 2, df)
    # При неполном ранге не все отдельные коэффициенты идентифицируемы.
    identifiable = np.linalg.norm(np.eye(K) - matmul(Vt[keep].T, Vt[keep]), axis=0) < 1e-8
    se[~identifiable] = np.nan
    lower = b - t_crit * se
    upper = b + t_crit * se
    with np.errstate(divide="ignore", invalid="ignore"):
        t_value = b / se
    p_value = 2 * stats.t.sf(np.abs(t_value), df)

    return dict(n=n, K=K, rank=rank, df=df, b=b, y_hat=y_hat, e=e, SSR=SSR,
                TSS=TSS, s2=s2, s=s, R2=R2, R2_adj=R2_adj, RMSE=RMSE,
                se=se, t_crit=t_crit, lower=lower, upper=upper, t_value=t_value,
                p_value=p_value, identifiable=identifiable,
                leverage=np.sum(U[:,keep]**2, axis=1))


def diagnostics(x, X, y, r):
    """Дополнительный анализ применимости МНК и качества прогноза."""
    e = r["e"]
    n = r["n"]
    std_x = x.std(axis=0, ddof=1)
    std_y = y.std(ddof=1)
    standardized = r["b"][1:] * std_x / std_y
    standardized[~r["identifiable"][1:]] = np.nan
    marginal_r2 = np.array([
        np.corrcoef(x[:, j], y)[0, 1]**2 if std_x[j] > 0 else np.nan
        for j in range(x.shape[1])
    ])
    # Диагностика мультиколлинеарности: VIF_j = 1/(1-R_j²).
    vif = np.full(x.shape[1], np.nan)
    for j in range(x.shape[1]):
        if std_x[j] == 0:
            vif[j] = np.inf
            continue
        z = x[:, j]
        other = np.delete(X, j+1, axis=1)
        resid = z - matmul(other, np.linalg.lstsq(other, z, rcond=None)[0])
        ratio = (matmul(resid, resid)) / np.sum((z-z.mean())**2)
        vif[j] = 1 / ratio if ratio > 1e-12 else np.inf

    # Тест Бройша–Пагана (студентизированный LM): регрессия e² на X.
    e2 = e**2
    tss2 = np.sum((e2-e2.mean())**2)
    if tss2 > 0 and r["rank"] > 1:
        aux_resid = e2 - matmul(X, np.linalg.lstsq(X, e2, rcond=None)[0])
        lm = max(0.0, n * (1 - np.sum(aux_resid**2) / tss2))
        bp_p = stats.chi2.sf(lm, r["rank"]-1)
    else:
        lm, bp_p = np.nan, np.nan
    shapiro = stats.shapiro(e) if np.ptp(e) > 0 else (np.nan, np.nan)

    # LOOCV: предсказание каждой молекулы по остальным; не требует n переобучений.
    if np.all(1-r["leverage"] > 1e-10):
        loo_e = e / (1-r["leverage"])
        loo_rmse = np.sqrt(np.mean(loo_e**2))
        loo_r2 = 1 - (matmul(loo_e, loo_e)) / r["TSS"]
    else:
        loo_rmse, loo_r2 = np.nan, np.nan

    slopes = r["rank"]-1
    if slopes > 0 and r["SSR"] > 0:
        F = ((r["TSS"]-r["SSR"])/slopes)/(r["SSR"]/r["df"])
        F_p = stats.f.sf(max(F, 0), slopes, r["df"])
    else:
        F, F_p = np.nan, np.nan
    return dict(standardized=standardized, marginal_r2=marginal_r2, vif=vif,
                bp_lm=lm, bp_p=bp_p, shapiro_w=shapiro[0], shapiro_p=shapiro[1],
                loo_rmse=loo_rmse, loo_r2=loo_r2, F=F, F_p=F_p)


def save_plots(y, r, d, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ax = axes[0]
    ax.scatter(y, r["y_hat"], alpha=.75)
    lo = min(y.min(), r["y_hat"].min())
    hi = max(y.max(), r["y_hat"].max())
    ax.plot([lo, hi], [lo, hi], "--", color="black")
    ax.set(xlabel="Измеренный log P", ylabel="Расчётный log P",
           title=f"Прогноз (R² = {r['R2']:.3f})")
    axes[1].scatter(r["y_hat"], r["e"], alpha=.75)
    axes[1].axhline(0, linestyle="--", color="black")
    axes[1].set(xlabel="Расчётный log P", ylabel="Остаток e",
                title="Остатки")
    stats.probplot(r["e"], dist="norm", plot=axes[2])
    axes[2].set(xlabel="Теоретические квантили", ylabel="Квантили остатков",
                title="Q–Q диаграмма")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/"diagnostics.png", dpi=180)
    plt.close(fig)

    vals = d["standardized"]
    ids = np.flatnonzero(np.isfinite(vals))
    if len(ids):
        ids = ids[np.argsort(np.abs(vals[ids]))]
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.barh(np.array(FEATURES)[ids], vals[ids],
                color=np.where(vals[ids] >= 0, "#388b86", "#c46a57"))
        ax.axvline(0, color="black", lw=.8)
        ax.set(xlabel="Стандартизированный коэффициент", title="Вклад регрессоров")
        ax.grid(axis="x", alpha=.2)
        fig.tight_layout()
        fig.savefig(out/"importance.png", dpi=180)
        plt.close(fig)


def save_results(data, X, y, r, d, out):
    names = ["b0 (константа)"] + FEATURES
    table = pd.DataFrame({
        "regressor": names, "b": r["b"], "SE": r["se"], "t": r["t_value"],
        "p": r["p_value"], "CI_lower": r["lower"], "CI_upper": r["upper"],
        "standardized_b": np.r_[np.nan, d["standardized"]],
        "marginal_R2": np.r_[np.nan, d["marginal_r2"]], "VIF": np.r_[np.nan, d["vif"]],
        "identifiable": r["identifiable"]
    })
    table.to_csv(out/"coefficients.csv", index=False, float_format="%.10g")
    residuals = pd.DataFrame({
        "row": np.arange(1, len(y)+1), "y": y,
        "y_hat": r["y_hat"], "e": r["e"]
    })
    if "Вещество" in data.columns:
        residuals.insert(1, "Вещество", data["Вещество"])
    residuals.to_csv(out/"residuals.csv", index=False, float_format="%.10g")
    metrics = {k: r[k] for k in ["n","K","rank","df","SSR","s2","s","R2","R2_adj","RMSE","t_crit"]}
    metrics.update({k:d[k] for k in ["F","F_p","bp_lm","bp_p","shapiro_w","shapiro_p","loo_rmse","loo_r2"]})
    metrics["sum_e"] = float(r["e"].sum())
    metrics["max_abs_XT_e"] = float(np.max(np.abs(matmul(X.T, r["e"]))))
    pd.DataFrame([metrics]).to_csv(out/"metrics.csv", index=False, float_format="%.10g")
    data.describe(include="all").to_csv(out/"data_summary.csv")

    print(table.to_string(index=False, float_format=lambda z: f"{z:.5g}"))
    print("\nКачество модели:")
    for key, val in metrics.items():
        print(f"{key:>16}: {val:.8g}")
    print(f"\nРезультаты сохранены в {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", default="lipo.csv", type=Path)
    parser.add_argument("--target", help="точное имя столбца с экспериментальным log P")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not 0 < args.confidence < 1:
        parser.error("--confidence должен быть между 0 и 1.")
    try:
        data, x, X, y, _ = load_data(args.csv, args.target)
        r = fit_ols(X, y, args.confidence)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Исходная выборка:", data.shape)
    print(data.head().to_string(index=False))
    d = diagnostics(x, X, y, r)
    args.out.mkdir(parents=True, exist_ok=True)
    save_plots(y, r, d, args.out)
    save_results(data, X, y, r, d, args.out)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Выполняет код ноутбука lab2_polyreg.ipynb и выгружает числа для таблиц отчёта в tables.json.
Запуск: python make_tables.py (из папки report/). Для самого отчёта не нужен — tables.json уже лежит рядом."""
import json, os, contextlib, io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(os.path.join(HERE, "..", "lab2_polyreg.ipynb"), encoding="utf-8"))
ns = {}
plt.show = lambda *a, **k: None
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        src = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src, "<cell>", "exec"), ns)
        plt.close("all")

g = ns
FUNCS, NOISES, DATA, RES3, CV, LAMBDAS, M_VALUES = g["FUNCS"], g["NOISES"], g["DATA"], g["RES3"], g["CV"], g["LAMBDAS"], g["M_VALUES"]
fit, rmse, make_sample, cv_grid, argmin2, best_lambda = g["fit"], g["rmse"], g["make_sample"], g["cv_grid"], g["argmin2"], g["best_lambda"]
N_TRAIN, N_TEST, OK_RATIO = g["N_TRAIN"], g["N_TEST"], g["OK_RATIO"]
out = {}

# σ
out["sigma"] = {name: DATA[name, "нормальный"]["sigma"] for name in FUNCS}

# обусловленность
d = DATA["x·sin x", "нормальный"]; x_raw = d["x_tr"]; cond = []
for M in [3, 5, 10, 15]:
    P_raw = np.vander(x_raw, M + 1, increasing=True); P_t = g["design"](x_raw, M)
    cond.append([M, float(np.linalg.cond(P_raw.T @ P_raw)), float(np.linalg.cond(P_t.T @ P_t))])
out["cond"] = cond

# RMSE по M
out["rmse"] = {noise: {name: {"train": RES3[name, noise][0].tolist(), "test": RES3[name, noise][1].tolist(),
                              "median": RES3[name, noise][2].tolist()} for name in FUNCS} for noise in NOISES}

# рост коэффициентов (cos x, нормальный)
d = DATA["cos x", "нормальный"]; rows = []
for M in [1, 3, 5, 7, 9, 11, 13, 15]:
    w = fit(d["x_tr"], d["y_tr"], M)
    rows.append([M, float(np.abs(w).max()), float(np.linalg.norm(w[1:])), rmse(w, d["x_tr"], d["y_tr"]), rmse(w, d["x_te"], d["y_te"])])
out["coef_growth"] = rows

# задание 4: таблица по M ∈ {9, 12, 15}
rows = []
for name in FUNCS:
    for noise in NOISES:
        d = DATA[name, noise]; te3 = RES3[name, noise][1]; best0 = float(te3.min()); M0 = int(np.argmin(te3))
        for M in [9, 12, 15]:
            lam, best, te0 = best_lambda(d, M)
            rows.append([name, noise, M, float(te0), float(lam), float(best), best0, M0, float(best / best0)])
out["task4"] = rows

# задание 4: 10 выборок
rows = []
for name, (f, _) in FUNCS.items():
    for noise in NOISES:
        sigma = DATA[name, noise]["sigma"]; lam_s, te0_s, teb_s, best0_s, ratio = [], [], [], [], []
        for s in range(10):
            rng = np.random.default_rng(3000 + s)
            a, b = make_sample(f, N_TRAIN, sigma, noise, rng); c, e = make_sample(f, N_TEST, sigma, noise, rng)
            dd = dict(x_tr=a, y_tr=b, x_te=c, y_te=e)
            lam, best, te0 = best_lambda(dd, 15)
            best0 = min(rmse(fit(a, b, M), c, e) for M in M_VALUES)
            lam_s.append(lam); te0_s.append(te0); teb_s.append(best); best0_s.append(best0); ratio.append(best / best0)
        rows.append([name, noise, float(min(lam_s)), float(max(lam_s)), float(np.median(te0_s)), float(np.median(teb_s)),
                     float(np.median(best0_s)), float(np.median(ratio)), float(max(ratio)), int(sum(r <= OK_RATIO for r in ratio))])
out["task4_samples"] = rows

# коэффициенты vs λ (x·sin x, нормальный, M=15)
d = DATA["x·sin x", "нормальный"]; rows = []
for lam in [0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]:
    w = fit(d["x_tr"], d["y_tr"], 15, lam)
    rows.append([lam, float(np.abs(w).max()), float(np.linalg.norm(w[1:])), rmse(w, d["x_tr"], d["y_tr"]), rmse(w, d["x_te"], d["y_te"])])
out["coef_lambda"] = rows

# кросс-валидация: основные выборки
rows = []
for name in FUNCS:
    for noise in NOISES:
        d = DATA[name, noise]; c = CV[name, noise]
        M1, l1, e1 = argmin2(c["loo"]); M2, l2, e2 = argmin2(c["k5"]); M3, l3, e3 = argmin2(c["test"])
        t1 = c["test"][M1, list(LAMBDAS).index(l1)]; t2 = c["test"][M2, list(LAMBDAS).index(l2)]
        rows.append([name, noise, int(M1), float(l1), float(e1), float(t1), int(M2), float(l2), float(e2), float(t2), int(M3), float(l3), float(e3), d["sigma"]])
out["cv"] = rows

# кросс-валидация: 10 выборок
rows = []
for name, (f, _) in FUNCS.items():
    for noise in NOISES:
        sigma = DATA[name, noise]["sigma"]; Ms, ls, ratio, ratio_in = [], [], [], []
        for s in range(10):
            rng = np.random.default_rng(4000 + s)
            a, b = make_sample(f, N_TRAIN, sigma, noise, rng); c, e = make_sample(f, N_TEST, sigma, noise, rng)
            M1, l1, _ = argmin2(cv_grid(a, b, N_TRAIN))
            inside = (c >= a.min()) & (c <= a.max())
            W = {(M, lam): fit(a, b, M, lam) for M in M_VALUES for lam in LAMBDAS}
            t_min = min(rmse(w, c, e) for w in W.values()); t_min_in = min(rmse(w, c[inside], e[inside]) for w in W.values())
            Ms.append(int(M1)); ls.append(float(l1))
            ratio.append(rmse(W[M1, l1], c, e) / t_min); ratio_in.append(rmse(W[M1, l1], c[inside], e[inside]) / t_min_in)
        rows.append([name, noise, sorted(Ms), min(ls), max(ls), float(np.median(ratio)), float(max(ratio)), float(np.median(ratio_in)), float(max(ratio_in))])
out["cv_samples"] = rows

json.dump(out, open(os.path.join(HERE, "tables.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("OK: tables.json")

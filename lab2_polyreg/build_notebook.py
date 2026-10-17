# -*- coding: utf-8 -*-
"""Собирает lab2_polyreg.ipynb: выполняет ячейки и записывает выводы (текст + картинки)."""
import json, io, base64, contextlib, os, sys, shutil

CELLS = []  # (type, source)
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

# ---------------------------------------------------------------------------
md(r"""
# Лабораторная работа № 2. Полиномиальная регрессия. Регуляризация. Кросс-валидация

Задания 3–5 со стр. 87 пособия А. В. Пролубникова «Машинное обучение. Нейронные сети» (НГУ, 2025).

**Задание 3.** Реализовать восстановление функциональной зависимости методом наименьших квадратов с помощью полиномиальной регрессии: а) $M\in\{0,1,\dots,15\}$; б) ошибку измерения моделировать двумя способами — как равномерно и как нормально распределённую случайную величину; в) значения $x$ генерировать случайно из заданного интервала по равномерному распределению; г) распознаваемые зависимости: $y=\cos x$, $y=5x^3+x^2+5$, $y=x\sin x$, $x\in[0,2\pi]$.

**Задание 4.** При тех же условиях реализовать регуляризацию для полиномиальной регрессии и показать, что переобучение может быть устранено при некоторых значениях $M$ и $\lambda$. Найти эти значения для выбранных функций и некоторых выборок.

**Задание 5.** Реализовать кросс-валидацию для полиномиальной регрессии с регуляризацией. Определить наилучшую пару $(M,\lambda)$ для восстановления зависимостей из задания 4.

## Теория (раздел 4 пособия)

**Задача 1.** Дана выборка $\{x^{(i)},y^{(i)}\}_{i=1}^N$, $y^{(i)}=f(x^{(i)})+\varepsilon^{(i)}$. Ищем $\tilde f(w,x)$, минимизирующую функцию ошибки
$$E(w)=\frac12\sum_{i=1}^N\bigl(y^{(i)}-\tilde f(w,x^{(i)})\bigr)^2. \qquad (2)$$

**Полиномиальная регрессия (4.3).** Базисные функции $1,x,\dots,x^M$:
$$\tilde f(w,x)=w_0+w_1x+\dots+w_Mx^M. \qquad (6)$$
Условие минимума $\partial E/\partial w_i=0$, $i=\overline{0,M}$, даёт систему линейных уравнений (задание 2)
$$\sum_{j=0}^M a_{ij}w_j=b_i,\qquad a_{ij}=\sum_{k=1}^N x_k^{\,i+j},\quad b_i=\sum_{k=1}^N x_k^{\,i}y_k .$$
В матричной записи: $\Phi^{\mathsf T}\Phi\,w=\Phi^{\mathsf T}y$, где $\Phi_{kj}=x_k^{\,j}$ — матрица плана $N\times(M+1)$. Система разрешима однозначно, когда $\Phi$ имеет полный столбцовый ранг, т. е. среди $x_k$ не меньше $M+1$ различных значений; при $N<M+1$ решений бесконечно много (полином проходит через все точки).

**Переобучение (4.4)** — малая ошибка на обучающей выборке при плохом прогнозе в остальных точках. Способы устранения: увеличение мощности выборки и регуляризация.

**Регуляризация (4.5).** К функции ошибки добавляется штраф за большие коэффициенты (тихоновская / гребневая регуляризация, $q=2$):
$$E_\lambda(w)=\frac12\sum_{i=1}^N\bigl(y^{(i)}-\tilde f(w,x^{(i)})\bigr)^2+\frac{\lambda}{2}\|w\|^2,\qquad \|w\|^2=\sum_{i=1}^M w_i^2 \qquad (8)$$
($w_0$ не штрафуется). Минимум достигается на решении системы $(\Phi^{\mathsf T}\Phi+\lambda R)\,w=\Phi^{\mathsf T}y$, $R=\mathrm{diag}(0,1,\dots,1)$ — при $\lambda>0$ она невырождена всегда.

**Кросс-валидация (4.6).** Выборка случайно разбивается на $K$ равных частей $S_1,\dots,S_K$; $K$ раз модель обучается на $K-1$ частях и проверяется на оставшейся, ошибки усредняются. При $K=N$ — поэлементная кросс-валидация (рекомендуется для небольших выборок). **Задача 3 (стр. 83):** выбрать пару $(M,\lambda)$, при которой усреднённая ошибка $E(w)$ вида (2) на контрольных частях минимальна, при том что обучение минимизирует $E_\lambda(w)$ вида (8).

**МНК и максимальное правдоподобие (4.7).** МНК совпадает с методом максимального правдоподобия, если ошибки измерений распределены нормально; для равномерного шума такого обоснования нет — проверим, как это сказывается на практике.

### Решения, принятые в работе

* **Мощность выборки.** Обучающая выборка $N=20$ точек (в пособии: при $N\le 10$ переобучение возникает уже с $M\approx10$; при $N=20$ картина та же, но «честнее» — при $M=15$ система ещё невырождена). Тестовая выборка — 200 точек из того же распределения; на ней измеряется качество прогноза, при обучении она не используется.
* **Уровень шума.** $\sigma=5\,\%$ размаха функции на $[0,2\pi]$: для $\cos x$ это $0{,}1$, для $5x^3+x^2+5$ — $64$, для $x\sin x$ — $0{,}33$. Равномерный шум $U(-a,a)$ берём с той же дисперсией: $a=\sigma\sqrt3$, так что два вида шума сравнимы.
* **Мера качества.** Кроме $E(w)$ сравниваем выборки разного размера через $\mathrm{RMSE}=\sqrt{2E(w)/N}$ — корень из средней квадратичной ошибки; его «идеальное» значение равно $\sigma$ (меньше шума предсказать нельзя).
* **Масштабирование $x$.** Перед построением $\Phi$ делаем аффинную замену $t=(x-\pi)/\pi\in[-1,1]$. Полином степени $M$ от $t$ — это тот же класс функций, что полином степени $M$ от $x$, поэтому решение МНК не меняется, а число обусловленности системы падает с $10^{28}$ до $10^{14}$ при $M=15$ (без замены задача на $x\in[0,2\pi]$ численно нерешаема: $x^{15}\sim10^{12}$). Регуляризация штрафует коэффициенты при $t^j$ — все они одного масштаба, что и предполагает формула (8).
* Случайность зафиксирована (`SEED = 42`), все результаты воспроизводимы.
""")

code(r"""
import numpy as np
import matplotlib.pyplot as plt

SEED = 42
A, B = 0.0, 2 * np.pi            # интервал, из которого берутся x
N_TRAIN, N_TEST = 20, 200        # мощность обучающей и тестовой выборок
M_VALUES = list(range(16))       # степени полинома по заданию: M = 0, 1, ..., 15
NOISE_FRAC = 0.05                # σ шума = 5 % размаха функции на [A, B]
""")

# ---------------------------------------------------------------------------
md(r"""
## 1. Генерация выборок (задание 3, пункты б–г)

$x^{(i)}\sim U[0,2\pi]$, $y^{(i)}=f(x^{(i)})+\varepsilon^{(i)}$. Шум либо равномерный $U(-a,a)$, либо нормальный $\mathcal N(0,\sigma^2)$; дисперсии равны ($a=\sigma\sqrt3$).
""")

code(r"""
FUNCS = {   # имя -> (функция, подпись для графиков)
    "cos x":     (lambda x: np.cos(x),           r"$y=\cos x$"),
    "5x³+x²+5":  (lambda x: 5*x**3 + x**2 + 5,   r"$y=5x^3+x^2+5$"),
    "x·sin x":   (lambda x: x * np.sin(x),        r"$y=x\sin x$"),
}
NOISES = ["равномерный", "нормальный"]

def noise_sigma(f):
    # σ ошибки измерения: NOISE_FRAC от размаха функции на [A, B]
    v = f(np.linspace(A, B, 10001))
    return NOISE_FRAC * (v.max() - v.min())

def make_sample(f, N, sigma, noise, rng):
    # x ~ U[A, B]; y = f(x) + ε, ε — равномерная или нормальная с дисперсией σ²
    x = rng.uniform(A, B, N)
    if noise == "равномерный":
        a = sigma * np.sqrt(3)                  # U(-a, a) имеет дисперсию a²/3 = σ²
        eps = rng.uniform(-a, a, N)
    else:
        eps = rng.normal(0.0, sigma, N)
    return x, f(x) + eps

# основные выборки: для каждой функции и каждого вида шума — обучающая и тестовая
DATA = {}
for name, (f, _) in FUNCS.items():
    for noise in NOISES:
        rng = np.random.default_rng(SEED)
        sigma = noise_sigma(f)
        x_tr, y_tr = make_sample(f, N_TRAIN, sigma, noise, rng)
        x_te, y_te = make_sample(f, N_TEST, sigma, noise, rng)
        DATA[name, noise] = dict(f=f, sigma=sigma, x_tr=x_tr, y_tr=y_tr, x_te=x_te, y_te=y_te)

GRID = np.linspace(A, B, 400)    # сетка для рисования кривых
fig, axes = plt.subplots(2, 3, figsize=(12, 5.6))
for c, (name, (f, label)) in enumerate(FUNCS.items()):
    for r, noise in enumerate(NOISES):
        d = DATA[name, noise]; ax = axes[r, c]
        ax.plot(GRID, f(GRID), "g-", lw=1.5, label="истинная $f$")
        ax.plot(d["x_tr"], d["y_tr"], "bo", ms=5, label=f"обучающая, $N={N_TRAIN}$")
        ax.plot(d["x_te"], d["y_te"], ".", color="gray", ms=3, alpha=0.7, label=f"тестовая, $N={N_TEST}$")
        ax.set_title(f"{label}, шум {noise}, σ={d['sigma']:.3g}", fontsize=10)
        if r == 1: ax.set_xlabel("x")
axes[0, 0].legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 2. Полиномиальная регрессия методом наименьших квадратов

`normal_system` строит систему $\sum_j a_{ij}w_j=b_i$ ровно по формулам задания 2 (плюс $\lambda$ на диагонали, кроме элемента для $w_0$). `fit` решает ту же задачу численно устойчивее — как задачу наименьших квадратов для матрицы $\Phi$ (SVD, `np.linalg.lstsq`): число обусловленности $\Phi$ — корень из числа обусловленности $\Phi^{\mathsf T}\Phi$. Регуляризация реализована дописыванием строк $\sqrt{\lambda}\,e_j$ к $\Phi$ и нулей к $y$: $\|\Phi w-y\|^2+\lambda\|w_{1:M}\|^2$ — это в точности $2E_\lambda(w)$. Ниже проверяется, что оба способа дают одно и то же $w$.
""")

code(r"""
def scale(x):
    # аффинная замена x ∈ [A, B] -> t ∈ [-1, 1]
    return (x - (A + B) / 2) / ((B - A) / 2)

def design(x, M):
    # матрица плана Φ: Φ[k, j] = t_k^j, j = 0..M
    return np.vander(scale(x), M + 1, increasing=True)

def normal_system(x, y, M, lam=0.0):
    # a_ij = Σ_k t_k^(i+j), b_i = Σ_k t_k^i y_k  (задание 2); + λ на диагонали, кроме w_0
    t = scale(x)
    s = np.vander(t, 2 * M + 1, increasing=True).sum(axis=0)       # s[q] = Σ_k t_k^q
    Amat = s[np.add.outer(np.arange(M + 1), np.arange(M + 1))]      # a_ij = s[i + j]
    b = (np.vander(t, M + 1, increasing=True) * y[:, None]).sum(axis=0)
    R = np.eye(M + 1); R[0, 0] = 0.0
    return Amat + lam * R, b

def fit(x, y, M, lam=0.0):
    # МНК с гребневой регуляризацией: min ||Φw − y||² + λ||w_{1..M}||²
    Phi = design(x, M)
    if lam > 0:
        R = np.sqrt(lam) * np.eye(M + 1); R[0, 0] = 0.0
        Phi = np.vstack([Phi, R]); y = np.concatenate([y, np.zeros(M + 1)])
    return np.linalg.lstsq(Phi, y, rcond=None)[0]

def predict(w, x):
    return design(x, len(w) - 1) @ w

def E(w, x, y):
    # функция ошибки (2) из пособия
    return 0.5 * np.sum((predict(w, x) - y) ** 2)

def rmse(w, x, y):
    # sqrt(2E/N) — сопоставимо между выборками разного размера; идеал = σ
    return np.sqrt(np.mean((predict(w, x) - y) ** 2))

# --- проверки ---
d = DATA["x·sin x", "нормальный"]
print("Совпадение решения нормальной системы и lstsq (относительная разница):")
for M in [3, 6, 9]:
    for lam in [0.0, 1e-2]:
        Amat, b = normal_system(d["x_tr"], d["y_tr"], M, lam)
        w1 = np.linalg.solve(Amat, b); w2 = fit(d["x_tr"], d["y_tr"], M, lam)
        print(f"  M={M}, λ={lam:g}: {np.abs(w1 - w2).max() / np.abs(w2).max():.1e}")

x0 = np.random.default_rng(1).uniform(A, B, 20); y0 = 5*x0**3 + x0**2 + 5     # без шума
print(f"Кубическая функция без шума, M=3: RMSE = {rmse(fit(x0, y0, 3), x0, y0):.1e}  (восстановлена точно)")

print("\nЧисло обусловленности матрицы ΦᵀΦ для x ∈ [0, 2π] и после замены t ∈ [-1, 1]:")
x_raw = d["x_tr"]
for M in [3, 5, 10, 15]:
    P_raw = np.vander(x_raw, M + 1, increasing=True); P_t = design(x_raw, M)
    print(f"  M={M:2d}:  cond(ΦᵀΦ) по x = {np.linalg.cond(P_raw.T @ P_raw):9.2e},   по t = {np.linalg.cond(P_t.T @ P_t):9.2e}")
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. Задание 3: восстановление зависимостей при $M=0,\dots,15$

### 3.1. Как выглядят полиномы разных степеней

Зелёная линия — истинная функция, синие точки — обучающая выборка, красная — полином $\tilde f(w,x)$. Ось $y$ ограничена окрестностью размаха функции, поэтому при больших $M$ полином «вылетает» за пределы графика.
""")

code(r"""
SHOW_M = [0, 1, 3, 5, 9, 15]

def plot_fits(noise, lam=0.0, Ms=SHOW_M, title=None):
    fig, axes = plt.subplots(3, len(Ms), figsize=(2.6 * len(Ms), 7.2))
    for r, (name, (f, label)) in enumerate(FUNCS.items()):
        d = DATA[name, noise]; fv = f(GRID); pad = 0.6 * (fv.max() - fv.min())
        for c, M in enumerate(Ms):
            ax = axes[r, c]
            w = fit(d["x_tr"], d["y_tr"], M, lam)
            ax.plot(GRID, fv, "g-", lw=1.3)
            ax.plot(d["x_tr"], d["y_tr"], "bo", ms=3.5)
            ax.plot(GRID, predict(w, GRID), "r-", lw=1.3)
            ax.set_ylim(fv.min() - pad, fv.max() + pad); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"M={M}, RMSE тест {rmse(w, d['x_te'], d['y_te']):.3g}", fontsize=8)
            if c == 0: ax.set_ylabel(label, fontsize=10)
    plt.suptitle(title or f"Полиномы разных степеней, шум {noise}, N={N_TRAIN}", y=1.0)
    plt.tight_layout(); plt.show()

plot_fits("нормальный")
""")

code(r"""
plot_fits("равномерный")
""")

md(r"""
### 3.2. Ошибка на обучающей и тестовой выборках в зависимости от $M$

Тонкие линии — основная выборка (`SEED = 42`), жирная — медиана тестовой ошибки по 30 случайным выборкам того же размера (медиана, а не среднее, потому что при $M\ge12$ ошибка на отдельных выборках достигает $10^5$ и среднее теряет смысл). Пунктир — уровень шума $\sigma$.
""")

code(r"""
N_REP = 30

def curves(name, noise, N=N_TRAIN, lam=0.0, Ms=M_VALUES):
    # train/test RMSE для основной выборки и медиана теста по N_REP случайным выборкам
    d = DATA[name, noise]; f = d["f"]; sigma = d["sigma"]
    tr = np.array([rmse(fit(d["x_tr"], d["y_tr"], M, lam), d["x_tr"], d["y_tr"]) for M in Ms])
    te = np.array([rmse(fit(d["x_tr"], d["y_tr"], M, lam), d["x_te"], d["y_te"]) for M in Ms])
    reps = []
    for s in range(N_REP):
        rng = np.random.default_rng(1000 + s)
        a, b = make_sample(f, N, sigma, noise, rng); c, e = make_sample(f, N_TEST, sigma, noise, rng)
        reps.append([rmse(fit(a, b, M, lam), c, e) for M in Ms])
    return tr, te, np.median(reps, axis=0)

RES3 = {}
fig, axes = plt.subplots(2, 3, figsize=(12, 6))
for c, (name, (f, label)) in enumerate(FUNCS.items()):
    for r, noise in enumerate(NOISES):
        tr, te, med = curves(name, noise); RES3[name, noise] = (tr, te, med)
        ax = axes[r, c]; sigma = DATA[name, noise]["sigma"]
        ax.semilogy(M_VALUES, tr, "b.-", lw=1, label="обучающая")
        ax.semilogy(M_VALUES, te, "r.-", lw=1, label="тестовая")
        ax.semilogy(M_VALUES, med, "r-", lw=2.5, alpha=0.45, label=f"тест, медиана {N_REP} выборок")
        ax.axhline(sigma, color="gray", ls="--", lw=1, label="σ шума")
        ax.set_title(f"{label}, шум {noise}", fontsize=10); ax.set_xticks(M_VALUES)
        ax.set_ylim(sigma / 4, None)
        if r == 1: ax.set_xlabel("M")
        if c == 0: ax.set_ylabel("RMSE")
axes[0, 0].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

code(r"""
for noise in NOISES:
    print(f"RMSE, шум {noise} (обучающая / тестовая, основная выборка; медиана теста по {N_REP} выборкам)")
    print("  M | " + " | ".join(f"{name:^28}" for name in FUNCS))
    for i, M in enumerate(M_VALUES):
        row = []
        for name in FUNCS:
            tr, te, med = RES3[name, noise]
            row.append(f"{tr[i]:8.3g} /{te[i]:9.3g}  ({med[i]:8.3g})")
        print(f" {M:2d} | " + " | ".join(row))
    best = {name: int(np.argmin(RES3[name, noise][1])) for name in FUNCS}
    best_med = {name: int(np.argmin(RES3[name, noise][2])) for name in FUNCS}
    print("  лучшее M по тестовой ошибке (основная выборка):", best, "; по медиане:", best_med, "\n")
""")

md(r"""
### 3.3. Почему полином высокой степени ведёт себя так: рост коэффициентов

При переобучении полином проходит почти через все точки выборки, а между ними сильно колеблется; это достигается огромными по модулю коэффициентами с чередующимися знаками, которые взаимно компенсируются в точках выборки. Именно это и штрафует регуляризация (8).
""")

code(r"""
d = DATA["cos x", "нормальный"]
print("y = cos x, нормальный шум: коэффициенты полинома (по t ∈ [-1, 1])")
print("  M |   max|w_j|   |   ||w||   | RMSE обуч. | RMSE тест")
for M in [1, 3, 5, 7, 9, 11, 13, 15]:
    w = fit(d["x_tr"], d["y_tr"], M)
    print(f" {M:2d} | {np.abs(w).max():11.4g} | {np.linalg.norm(w[1:]):9.4g} | {rmse(w, d['x_tr'], d['y_tr']):10.3f} | {rmse(w, d['x_te'], d['y_te']):9.3g}")
""")

md(r"""
### 3.4. Первый способ борьбы с переобучением — увеличение мощности выборки

Медиана тестовой ошибки по 20 выборкам при $N\in\{10,20,50,200\}$ (нормальный шум). При $N=10$ и $M\ge9$ полином проходит через все точки точно (при $M+1>N$ система вырождена — берём решение с минимальной нормой). При $N=200$ переобучения нет даже при $M=15$: тестовая ошибка остаётся на уровне $\sigma$.
""")

code(r"""
N_LIST = [10, 20, 50, 200]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for c, (name, (f, label)) in enumerate(FUNCS.items()):
    d = DATA[name, "нормальный"]; ax = axes[c]
    for N in N_LIST:
        reps = []
        for s in range(20):
            rng = np.random.default_rng(2000 + s)
            a, b = make_sample(f, N, d["sigma"], "нормальный", rng); cc, e = make_sample(f, N_TEST, d["sigma"], "нормальный", rng)
            reps.append([rmse(fit(a, b, M), cc, e) for M in M_VALUES])
        ax.semilogy(M_VALUES, np.median(reps, axis=0), ".-", label=f"N={N}")
    ax.axhline(d["sigma"], color="gray", ls="--", lw=1)
    ax.set_title(label, fontsize=10); ax.set_xlabel("M"); ax.set_xticks(M_VALUES); ax.set_ylim(d["sigma"] / 4, None)
    if c == 0: ax.set_ylabel("RMSE тест (медиана)")
axes[0].legend(fontsize=8)
plt.suptitle("Тестовая ошибка без регуляризации при разной мощности выборки N"); plt.tight_layout(); plt.show()
""")

md(r"""
### Обсуждение результатов задания 3

* **Переобучение воспроизводится** для всех трёх функций и обоих видов шума: ошибка на обучающей выборке монотонно убывает с ростом $M$, а тестовая ошибка после минимума растёт — сначала умеренно ($M=8$–$11$: в 2–10 раз), затем взрывообразно ($M=14$–$15$: в сотни и тысячи раз; абсолютные значения RMSE — сотни для $\cos x$ и $x\sin x$, $10^5$ для $5x^3+x^2+5$). Это согласуется с пособием (переобучение при $M\ge10$ для небольших выборок).
* **Лучшие степени без регуляризации:** $\cos x$ — $M=4$–$7$; $5x^3+x^2+5$ — $M=2$–$3$ (истинная степень 3, но при шуме $\sigma=64$ кубическое слагаемое на части выборок статистически неотличимо от квадратичного — по медиане 30 выборок лучшее всё же $M=3$); $x\sin x$ — $M=5$–$7$. Минимальная тестовая ошибка на 5–30 % выше $\sigma$ — это цена оценивания $M+1$ параметров по 20 точкам.
* **Механизм переобучения** — рост коэффициентов: при $M=15$ $\max|w_j|\sim10^5$ против $\sim2$ при $M=3$. Полином проходит вблизи всех обучающих точек, а между ними и особенно у краёв интервала, где точек мало, уходит на сотни и тысячи.
* **Увеличение выборки** устраняет переобучение само по себе: при $N=200$ полином 15-й степени даёт ошибку на уровне $\sigma$, при $N=50$ — не более чем втрое выше $\sigma$.
* **Вид шума** на результат МНК практически не влияет: таблицы для равномерного и нормального шума совпадают по положению минимума и по его величине. По разделу 4.7 МНК обоснован как метод максимального правдоподобия только для нормального шума, но он остаётся несмещённой оценкой при любом шуме с нулевым средним.
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. Задание 4: регуляризация

Решаем $(\Phi^{\mathsf T}\Phi+\lambda R)w=\Phi^{\mathsf T}y$ при $\lambda>0$ (функция `fit(..., lam)` выше). Сетка значений: $\lambda=0$ и $\lambda=10^{-10},10^{-9.5},\dots,10^{2}$.

### 4.1. Полином степени $M=15$ при разных $\lambda$
""")

code(r"""
LAMBDAS = np.concatenate([[0.0], 10.0 ** np.arange(-10, 2.01, 0.5)])   # 0 и 10^-10 ... 10^2
LAM_TICKS = [0] + list(range(5, len(LAMBDAS), 4))                        # позиции подписей на оси λ: 0, 1e-8, 1e-6, ..., 1e2
LAM_LABELS = ["0"] + [f"1e{int(round(np.log10(LAMBDAS[i])))}" for i in LAM_TICKS[1:]]

def plot_fits_lambda(noise, M, lams):
    fig, axes = plt.subplots(3, len(lams), figsize=(2.6 * len(lams), 7.2))
    for r, (name, (f, label)) in enumerate(FUNCS.items()):
        d = DATA[name, noise]; fv = f(GRID); pad = 0.6 * (fv.max() - fv.min())
        for c, lam in enumerate(lams):
            ax = axes[r, c]; w = fit(d["x_tr"], d["y_tr"], M, lam)
            ax.plot(GRID, fv, "g-", lw=1.3); ax.plot(d["x_tr"], d["y_tr"], "bo", ms=3.5)
            ax.plot(GRID, predict(w, GRID), "r-", lw=1.3)
            ax.set_ylim(fv.min() - pad, fv.max() + pad); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"λ={lam:g}, RMSE тест {rmse(w, d['x_te'], d['y_te']):.3g}", fontsize=8)
            if c == 0: ax.set_ylabel(label, fontsize=10)
    plt.suptitle(f"M={M}, шум {noise}: регуляризация с разными λ", y=1.0); plt.tight_layout(); plt.show()

plot_fits_lambda("нормальный", 15, [0, 1e-8, 1e-5, 1e-3, 1e-1, 10])
""")

md(r"""
### 4.2. Ошибка в зависимости от $\lambda$

Для $M=9$ и $M=15$: сплошная линия — тестовая ошибка, пунктир — обучающая. Точка $\lambda=0$ помещена слева от сетки.
""")

code(r"""
RES4 = {}   # (name, noise, M) -> (train[λ], test[λ])
fig, axes = plt.subplots(2, 3, figsize=(12, 6))
xs = np.arange(len(LAMBDAS))
for c, (name, (f, label)) in enumerate(FUNCS.items()):
    for r, noise in enumerate(NOISES):
        d = DATA[name, noise]; ax = axes[r, c]
        for M, col in [(9, "C1"), (15, "C3")]:
            W = [fit(d["x_tr"], d["y_tr"], M, lam) for lam in LAMBDAS]
            tr = np.array([rmse(w, d["x_tr"], d["y_tr"]) for w in W]); te = np.array([rmse(w, d["x_te"], d["y_te"]) for w in W])
            RES4[name, noise, M] = (tr, te)
            ax.semilogy(xs, te, "-", color=col, lw=1.8, label=f"M={M}, тест")
            ax.semilogy(xs, tr, "--", color=col, lw=1, label=f"M={M}, обуч.")
        ax.axhline(d["sigma"], color="gray", ls="--", lw=1)
        ax.axhline(RES3[name, noise][1].min(), color="g", ls=":", lw=1.2, label="лучшее без регуляризации")
        ax.set_xticks(LAM_TICKS); ax.set_xticklabels(LAM_LABELS, fontsize=8)
        ax.set_title(f"{label}, шум {noise}", fontsize=10); ax.set_ylim(d["sigma"] / 4, None)
        if r == 1: ax.set_xlabel("λ")
        if c == 0: ax.set_ylabel("RMSE")
axes[0, 0].legend(fontsize=7)
plt.tight_layout(); plt.show()
""")

md(r"""
### 4.3. Значения $M$ и $\lambda$, при которых переобучение устранено

Для каждой функции, вида шума и $M\in\{9,12,15\}$ находим $\lambda^*$, минимизирующее тестовую ошибку, и сравниваем её с ошибкой без регуляризации и с лучшим результатом, достижимым без регуляризации (минимум по $M$ из п. 3.2). Будем считать переобучение устранённым, если тестовая ошибка с $\lambda^*$ превышает лучшую нерегуляризованную не более чем на 25 % (без регуляризации при этих $M$ превышение — в разы и на порядки).
""")

code(r"""
OK_RATIO = 1.25   # порог: тест(λ*) / лучшее без регуляризации

def best_lambda(d, M, lams=LAMBDAS):
    te = np.array([rmse(fit(d["x_tr"], d["y_tr"], M, lam), d["x_te"], d["y_te"]) for lam in lams])
    j = int(np.argmin(te)); return lams[j], te[j], te[0]

print("функция      | шум         |  M | тест, λ=0 |    λ*    | тест, λ* | лучшее без рег. (M) | отношение | устранено?")
for name in FUNCS:
    for noise in NOISES:
        d = DATA[name, noise]; te3 = RES3[name, noise][1]; best0 = te3.min(); M0 = int(np.argmin(te3))
        for M in [9, 12, 15]:
            lam, best, te0 = best_lambda(d, M)
            ok = "да" if best <= OK_RATIO * best0 else "нет"
            print(f"{name:12s} | {noise:11s} | {M:2d} | {te0:9.3g} | {lam:8.3g} | {best:8.3g} | {best0:8.3g} ({M0:2d})       | {best / best0:9.2f} | {ok}")
""")

md(r"""
То же для «некоторых выборок»: 10 случайных обучающих выборок на каждую функцию и вид шума, $M=15$. Для каждой выборки своё $\lambda^*$; «отношение» — тест($\lambda^*$) / лучшее без регуляризации для той же выборки.
""")

code(r"""
print("функция      | шум         | λ* по 10 выборкам (диапазон) | медиана теста λ=0 | медиана теста λ* | медиана лучшего без рег. | отношение: медиана, худшее | устранено (из 10)")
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
        ok = sum(r <= OK_RATIO for r in ratio)
        print(f"{name:12s} | {noise:11s} | {min(lam_s):8.3g} … {max(lam_s):8.3g}        | {np.median(te0_s):17.3g} | {np.median(teb_s):16.3g} | {np.median(best0_s):24.3g} | {np.median(ratio):12.2f}, {max(ratio):8.2f} | {ok}")
""")

md(r"""
### 4.4. Как регуляризация действует на коэффициенты
""")

code(r"""
d = DATA["x·sin x", "нормальный"]
print("y = x·sin x, нормальный шум, M = 15")
print("    λ     |  max|w_j|  |   ||w||   | RMSE обуч. | RMSE тест")
for lam in [0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]:
    w = fit(d["x_tr"], d["y_tr"], 15, lam)
    print(f" {lam:8.0e} | {np.abs(w).max():10.4g} | {np.linalg.norm(w[1:]):9.4g} | {rmse(w, d['x_tr'], d['y_tr']):10.3f} | {rmse(w, d['x_te'], d['y_te']):9.3g}")
""")

md(r"""
### Обсуждение результатов задания 4

* **Переобучение устраняется регуляризацией** при любом $M$ до 15 включительно: для всех 6 наборов данных и $M\in\{9,12,15\}$ существует $\lambda^*$, при котором тестовая ошибка полинома превышает лучший нерегуляризованный результат не более чем на 25 % (а для $\cos x$ с нормальным шумом и $5x^3+x^2+5$ с равномерным регуляризованный полином 15-й степени не хуже или даже лучше), тогда как без регуляризации она больше в 3–3000 раз. На 10 случайных выборках для каждой функции тестовая ошибка при $\lambda^*$ в медиане на 2–13 % выше лучшей нерегуляризованной, переобучение устранено в 8–10 случаях из 10.
* **Рабочий диапазон** — $\lambda^*$ от $3\cdot10^{-5}$ до $0{,}3$; у $5x^3+x^2+5$ он чаще смещён к большим значениям ($10^{-2}$–$10^{0}$), потому что масштаб $y$, а с ним и коэффициентов, там на два порядка больше и штраф $\lambda\|w\|^2$ при малых $\lambda$ почти незаметен на фоне $E(w)$.
* **Зависимость от $\lambda$ немонотонна в области малых значений.** Уже $\lambda=10^{-10}$ уменьшает тестовую ошибку на 1–3 порядка: подавляются направления в пространстве коэффициентов, отвечающие малым сингулярным числам $\Phi$, — именно они дают огромные $w_j$. Дальше при $\lambda\in[10^{-8},10^{-5}]$ ошибка колеблется (регуляризация ещё слабая, полином остаётся «извилистым»), затем выходит на пологий минимум шириной в 2–3 порядка по $\lambda$, а при $\lambda\gtrsim1$ начинается недообучение — полином стягивается к константе $w_0$ и ошибка растёт к ошибке модели $M=0$.
* **Коэффициенты** при $\lambda^*$ уменьшаются с $10^5$ до $\sim10$ — того же порядка, что у полинома оптимальной степени без регуляризации; обучающая ошибка при этом растёт с «подозрительно малой» $0{,}09$ (при $\lambda=0$; это $\sigma/4$) до $0{,}20$ — уровня нерегуляризованного полинома оптимальной степени ($M=7$: $0{,}19$) — модель перестаёт подгоняться под шум.
* $M$ и $\lambda$ взаимозаменяемы: та же тестовая ошибка достигается либо малым $M$ без регуляризации, либо большим $M$ с $\lambda\sim10^{-3}$–$10^{-1}$. Но здесь $\lambda^*$ подбиралось по тестовой выборке, что на практике недоступно; выбирать пару нужно только по обучающим данным — это задание 5.
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. Задание 5: кросс-валидация и выбор пары $(M,\lambda)$

`kfold_rmse` реализует схему раздела 4.6: случайное разбиение обучающей выборки на $K$ частей равной мощности, $K$ обучений на $K-1$ частях с проверкой на оставшейся. Обучение минимизирует $E_\lambda(w)$, качество на контрольной части измеряется функцией ошибки (2) без регуляризации; суммарная ошибка по всем частям делится на $N$ — получаем $\mathrm{RMSE}_{CV}$. При $K=N$ — поэлементная кросс-валидация (leave-one-out), её пособие рекомендует для небольших выборок; её и используем как основную, 5-кратную — для сравнения.

Перебираем все пары $(M,\lambda)$: $16\times26=416$ пар, для каждой $K$ обучений. **Тестовая выборка при выборе не используется** — она нужна только чтобы проверить, насколько удачен выбор.
""")

code(r"""
def kfold_rmse(x, y, M, lam, K, rng):
    # кросс-валидация по разделу 4.6: K частей, обучаем на K-1, считаем ошибку (2) на оставшейся
    idx = rng.permutation(len(x)); folds = np.array_split(idx, K)
    sq = 0.0
    for k in range(K):
        test = folds[k]; train = np.concatenate([folds[j] for j in range(K) if j != k])
        w = fit(x[train], y[train], M, lam)
        sq += np.sum((predict(w, x[test]) - y[test]) ** 2)
    return np.sqrt(sq / len(x))

def cv_grid(x, y, K, seed=0):
    # таблица RMSE_CV для всех пар (M, λ); одно и то же разбиение для всех пар
    return np.array([[kfold_rmse(x, y, M, lam, K, np.random.default_rng(seed)) for lam in LAMBDAS] for M in M_VALUES])

def argmin2(G):
    i, j = np.unravel_index(np.argmin(G), G.shape); return M_VALUES[i], LAMBDAS[j], G[i, j]

CV = {}
for name in FUNCS:
    for noise in NOISES:
        d = DATA[name, noise]
        CV[name, noise] = dict(loo=cv_grid(d["x_tr"], d["y_tr"], N_TRAIN), k5=cv_grid(d["x_tr"], d["y_tr"], 5),
                               test=np.array([[rmse(fit(d["x_tr"], d["y_tr"], M, lam), d["x_te"], d["y_te"]) for lam in LAMBDAS] for M in M_VALUES]))
print("готово: таблицы RMSE_CV (LOO и 5-fold) и тестовой ошибки для всех (M, λ)")
""")

md(r"""
### 5.1. Карта ошибки кросс-валидации

Цвет — $\log_{10}(\mathrm{RMSE}_{CV}/\sigma)$ (0 — ошибка на уровне шума). Звезда — выбранная пара $(M,\lambda)$ (минимум LOO), кружок — пара с наименьшей ошибкой на тестовой выборке (её кросс-валидация не видит).
""")

code(r"""
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
for c, (name, (f, label)) in enumerate(FUNCS.items()):
    for r, noise in enumerate(NOISES):
        d = DATA[name, noise]; ax = axes[r, c]; G = CV[name, noise]["loo"]
        im = ax.imshow(np.log10(G / d["sigma"]), origin="lower", aspect="auto", cmap="viridis_r", vmin=-0.1, vmax=2)
        M1, l1, _ = argmin2(G); M2, l2, _ = argmin2(CV[name, noise]["test"])
        ax.plot(list(LAMBDAS).index(l1), M1, "r*", ms=14, mec="w")
        ax.plot(list(LAMBDAS).index(l2), M2, "wo", ms=9, mfc="none", mew=2)
        ax.set_xticks(LAM_TICKS); ax.set_xticklabels(LAM_LABELS, fontsize=8)
        ax.set_yticks(M_VALUES[::3])
        ax.set_title(f"{label}, шум {noise}\n★ LOO: M={M1}, λ={l1:.3g}    ○ тест: M={M2}, λ={l2:.3g}", fontsize=9)
        if r == 1: ax.set_xlabel("λ")
        if c == 0: ax.set_ylabel("M")
fig.colorbar(im, ax=axes, shrink=0.8, label="log10(RMSE_CV / σ)")
fig.suptitle("Поэлементная кросс-валидация: ошибка для всех пар (M, λ); ★ — минимум LOO, ○ — минимум тестовой ошибки", fontsize=11); plt.show()
""")

code(r"""
print("функция      | шум         |   LOO: (M, λ)      RMSE_CV  тест |  5-fold: (M, λ)     RMSE_CV  тест | минимум теста: (M, λ)  тест |   σ")
for name in FUNCS:
    for noise in NOISES:
        d = DATA[name, noise]; c = CV[name, noise]
        M1, l1, e1 = argmin2(c["loo"]); M2, l2, e2 = argmin2(c["k5"]); M3, l3, e3 = argmin2(c["test"])
        t1 = c["test"][M1, list(LAMBDAS).index(l1)]; t2 = c["test"][M2, list(LAMBDAS).index(l2)]
        print(f"{name:12s} | {noise:11s} | ({M1:2d}, {l1:8.3g}) {e1:8.3g} {t1:7.3g} | ({M2:2d}, {l2:8.3g}) {e2:8.3g} {t2:7.3g} | ({M3:2d}, {l3:8.3g}) {e3:9.3g} | {d['sigma']:.3g}")
""")

md(r"""
### 5.2. Итоговые полиномы с выбранными парами $(M,\lambda)$
""")

code(r"""
fig, axes = plt.subplots(2, 3, figsize=(12, 6))
for c, (name, (f, label)) in enumerate(FUNCS.items()):
    for r, noise in enumerate(NOISES):
        d = DATA[name, noise]; ax = axes[r, c]
        M1, l1, _ = argmin2(CV[name, noise]["loo"]); w = fit(d["x_tr"], d["y_tr"], M1, l1)
        ax.plot(GRID, f(GRID), "g-", lw=1.5, label="истинная $f$")
        ax.plot(d["x_tr"], d["y_tr"], "bo", ms=4, label="обучающая выборка")
        ax.plot(GRID, predict(w, GRID), "r-", lw=1.5, label=f"полином: M={M1}, λ={l1:g}")
        ax.set_title(f"{label}, шум {noise}: RMSE тест {rmse(w, d['x_te'], d['y_te']):.3g} (σ={d['sigma']:.3g})", fontsize=9)
        ax.legend(fontsize=7)
plt.suptitle("Результат выбора (M, λ) поэлементной кросс-валидацией"); plt.tight_layout(); plt.show()
""")

md(r"""
### 5.3. Устойчивость выбора: 10 случайных выборок

Для каждой функции и вида шума генерируем 10 обучающих выборок ($N=20$), для каждой выбираем $(M,\lambda)$ поэлементной кросс-валидацией и сравниваем тестовую ошибку выбранной модели с минимально достижимой (минимум тестовой ошибки по всем парам). Отношение считаем дважды: по всей тестовой выборке на $[0,2\pi]$ и только по тестовым точкам внутри отрезка $[\min x^{(i)},\max x^{(i)}]$, покрытого обучающей выборкой (случайные 20 точек оставляют у краёв интервала непокрытые участки длиной до 0,4–1).
""")

code(r"""
print("функция      | шум         | выбранные M (10 выборок)          | λ* (диапазон)       | тест/минимум на [0, 2π]: медиана, худшее | внутри диапазона обуч. x: медиана, худшее")
for name, (f, _) in FUNCS.items():
    for noise in NOISES:
        sigma = DATA[name, noise]["sigma"]; Ms, ls, ratio, ratio_in = [], [], [], []
        for s in range(10):
            rng = np.random.default_rng(4000 + s)
            a, b = make_sample(f, N_TRAIN, sigma, noise, rng); c, e = make_sample(f, N_TEST, sigma, noise, rng)
            M1, l1, _ = argmin2(cv_grid(a, b, N_TRAIN))
            inside = (c >= a.min()) & (c <= a.max())                      # тестовые точки внутри диапазона обучающих x
            W = {(M, lam): fit(a, b, M, lam) for M in M_VALUES for lam in LAMBDAS}
            t_min = min(rmse(w, c, e) for w in W.values()); t_min_in = min(rmse(w, c[inside], e[inside]) for w in W.values())
            Ms.append(M1); ls.append(l1)
            ratio.append(rmse(W[M1, l1], c, e) / t_min); ratio_in.append(rmse(W[M1, l1], c[inside], e[inside]) / t_min_in)
        print(f"{name:12s} | {noise:11s} | {str(sorted(Ms)):33s} | {min(ls):8.3g} … {max(ls):8.3g} | {np.median(ratio):22.2f}, {max(ratio):8.2f}   | {np.median(ratio_in):22.2f}, {max(ratio_in):8.2f}")
""")

md(r"""
### Обсуждение результатов задания 5

* **Кросс-валидация находит пары, близкие к оптимальным, не заглядывая в тестовую выборку.** Для основных выборок тестовая ошибка выбранной модели превышает минимально достижимую на 0–70 % и остаётся на уровне $\sigma$ (от $1{,}1\sigma$ до $1{,}9\sigma$); на 10 случайных выборках медиана превышения — 5–50 %.
* **Карта ошибок** имеет характерный вид: тёмный угол (малые $\lambda$, $M\ge10$) — переобучение, правый край ($\lambda\ge1$) и нижние строки ($M\le1$) — недообучение, а между ними — пологая «долина», вдоль которой увеличение $M$ компенсируется увеличением $\lambda$. Поэтому выбранное $M$ колеблется от выборки к выборке ($\cos x$: $M=4$–$6$; $5x^3+x^2+5$: $M=2$–$6$; $x\sin x$: $M=4$–$6$, в отдельных случаях больше), а тестовая ошибка при этом почти не меняется. $\lambda$ выбирается от $0$ до $10^{-2}$ ($0{,}3$ для $5x^3+x^2+5$).
* **Где кросс-валидация ошибается.** В 3 случаях из 60 выбрана пара $M=15$, $\lambda\approx3\cdot10^{-9}$ с тестовой ошибкой в 34 раза больше минимальной. Причина — не переобучение внутри данных (внутри отрезка, покрытого обучающими точками, ошибка этой модели лишь в 1,9 раза выше минимальной), а экстраполяция: в этой выборке $\max x^{(i)}=5{,}85$, и на непокрытом участке $(5{,}85;\,2\pi]$ полином 15-й степени уходит от функции на 20 единиц (для $\cos x$ при размахе функции 2). Кросс-валидация оценивает ошибку только там, где есть данные, и не может предсказать поведение модели вне их диапазона. Внутри диапазона обучающих $x$ выбранные модели во всех 60 случаях не хуже лучшей более чем в 1,3 раза (кроме этих трёх — 1,9). Практический вывод: при малой выборке нужно либо следить, чтобы она покрывала весь интервал, либо при равной CV-ошибке предпочитать меньшие $M$ — полиномы низкой степени экстраполируют безопаснее.
* **LOO и 5-fold** в 5 случаях из 6 дают одинаковые или соседние пары; в одном ($\cos x$, равномерный шум) LOO выбрала $M=14$, $\lambda=10^{-2}$, 5-fold — $M=5$, $\lambda=0$, тестовые ошибки $0{,}147$ и $0{,}112$ — обе на уровне $\sigma=0{,}1$. LOO при $N=20$ предпочтительнее: в каждом обучении участвуют 19 точек из 20, а не 16, и результат не зависит от случайного разбиения.
* **Цена:** $416$ пар $\times$ $20$ обучений $=8320$ решений МНК на одну выборку — доли секунды для полинома, но для трудоёмких моделей перебор по сетке становится проблемой (замечание пособия о вычислительной сложности).
""")

md(r"""
## Выводы

1. Реализована полиномиальная регрессия МНК (нормальная система из задания 2 и её устойчивое решение через SVD с масштабированием $x$ в $[-1,1]$), генерация выборок с равномерным и нормальным шумом, гребневая регуляризация и $K$-кратная кросс-валидация, включая поэлементную.
2. Для всех трёх зависимостей при $N=20$ переобучение возникает с $M\approx8$–$10$ и становится катастрофическим при $M\ge12$ (тестовая ошибка при $M=15$ больше $\sigma$ в 2000–3000 раз при обучающей ошибке в 2–4 раза ниже $\sigma$); механизм — рост коэффициентов до $10^5$. Лучшие степени без регуляризации: $\cos x$ — 4–7, $5x^3+x^2+5$ — 2–3, $x\sin x$ — 5–7. Увеличение выборки до $N=200$ устраняет переобучение даже при $M=15$.
3. Вид шума (равномерный/нормальный при равной дисперсии) на качество МНК практически не влияет, хотя МНК обоснован как метод максимального правдоподобия только для нормального шума.
4. Регуляризация устраняет переобучение при любом $M\le15$: при $\lambda^*\in[10^{-4},10^0]$ полином 15-й степени даёт тестовую ошибку в пределах 25 % от лучшего нерегуляризованного полинома (без регуляризации — в $10^3$ раз хуже); на 10 случайных выборках для каждой функции это выполняется в 8–10 случаях из 10, в остальных ошибка выше лучшей в 1,5–1,9 раза, но по-прежнему на уровне $\sigma$, а не в тысячи раз, как без регуляризации.
5. Поэлементная кросс-валидация, не используя тестовую выборку, выбирает пару $(M,\lambda)$ с тестовой ошибкой на уровне шума: $\cos x$ — $M=4$–$6$, $5x^3+x^2+5$ — $M=2$–$6$ с $\lambda$ до $0{,}3$, $x\sin x$ — $M=4$–$6$, $\lambda\le10^{-2}$. Расхождение с наилучшей достижимой ошибкой — в медиане 5–50 %. Её слабое место — экстраполяция: если обучающая выборка не покрывает край интервала, кросс-валидация не видит ошибки модели на этом краю (3 случая из 60).
""")

# ---------------------------------------------------------------------------
# Выполнение ячеек и сборка .ipynb
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
fig_dir = os.path.join(HERE, "report", "figures")
shutil.rmtree(fig_dir, ignore_errors=True); os.makedirs(fig_dir, exist_ok=True)

ns = {}
def fake_show():
    pass

cells_json = []
n_fig = 0
for typ, src in CELLS:
    if typ == "markdown":
        cells_json.append({"cell_type": "markdown", "metadata": {}, "source": src})
        continue
    outputs = []
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src, "<cell>", "exec"), ns)
        ns.setdefault("plt", plt).show = fake_show
    text = buf.getvalue()
    if text:
        outputs.append({"output_type": "stream", "name": "stdout", "text": text})
    for num in plt.get_fignums():
        fig = plt.figure(num)
        b = io.BytesIO(); fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
        n_fig += 1
        fig.savefig(os.path.join(fig_dir, f"fig{n_fig}.png"), dpi=150, bbox_inches="tight")   # те же картинки — для отчёта
        outputs.append({"output_type": "display_data", "metadata": {},
                        "data": {"image/png": base64.b64encode(b.getvalue()).decode()}})
    plt.close("all")
    cells_json.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                       "source": src, "outputs": outputs})

nb = {"cells": cells_json,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "lab2_polyreg.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
code_lines = sum(len(s.split("\n")) for t, s in CELLS if t == "code")
print(f"OK: {out}, ячеек {len(CELLS)}, строк кода {code_lines}, картинок {n_fig}")

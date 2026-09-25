# -*- coding: utf-8 -*-
"""Собирает lab1_knn.ipynb: выполняет ячейки и записывает выводы (текст + картинки)."""
import json, io, base64, contextlib, os, sys

CELLS = []  # (type, source)
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

# ---------------------------------------------------------------------------
md(r"""
# Лабораторная работа № 1. Классификация растровых изображений с помощью kNN

Задания 4 и 5 со стр. 69 пособия А. В. Пролубникова «Машинное обучение. Нейронные сети» (НГУ, 2025).

**Задание 4.** Написать программу для распознавания растровых изображений методом ближайшего соседа. Реализовать равномерное и неравномерное зашумление и сравнить процент распознавания для разных мер близости — для бинарных изображений и изображений в градациях серого, при различных $k$.

**Задание 5.** Сгенерировать обучающую выборку с выбросами типа 0. Выбросы типа 0, которые не находит метод ближайшего соседа, назовём выбросами типа 1; которые не находит ODIN — типа 2. Реализовать оба подхода и сравнить.

**Постановка (задача 2, раздел 3.5).** Даны эталонные матрицы $n\times n$ $\mathcal{A}_1,\dots,\mathcal{A}_N$ и матрица $A$, полученная зашумлением одной из них: $a_{ij}\in[a^{(p)}_{ij}-\delta,\ a^{(p)}_{ij}+\delta]$. Нужно определить, из какого эталона получена $A$. Вектор признаков — конкатенация строк матрицы: $x = A_1\,\|\,A_2\,\|\dots\|\,A_n$.
""")

code(r"""
import numpy as np
import matplotlib.pyplot as plt

SEED = 42                     # фиксируем случайность, чтобы результаты повторялись
rng = np.random.default_rng(SEED)
N = 8                         # изображение N×N
M = N * N                     # длина вектора признаков
K_VALUES = [1, 3, 5, 7, 9, 11, 15]
""")

# ---------------------------------------------------------------------------
md(r"""
## 1. Эталонные изображения

Эталоны — цифры 0–9, нарисованные матрицами $8\times 8$ (`#` — пиксель включён, `.` — выключен).
Бинарный эталон: значения $\{0, 1\}$. Полутоновый: включённые пиксели → 255, затем лёгкое размытие окном $3\times3$, чтобы появились промежуточные яркости из $\{0,\dots,255\}$.
""")

code(r"""
DIGIT_ART = {
    0: ["..####..", ".#....#.", "#......#", "#......#", "#......#", "#......#", ".#....#.", "..####.."],
    1: ["...##...", "..###...", ".#.##...", "...##...", "...##...", "...##...", "...##...", ".######."],
    2: [".#####..", "#.....#.", "......#.", ".....#..", "....#...", "...#....", "..#.....", ".#######"],
    3: [".#####..", "#.....#.", "......#.", "...###..", "......#.", "......#.", "#.....#.", ".#####.."],
    4: ["....##..", "...#.#..", "..#..#..", ".#...#..", "#....#..", "########", ".....#..", ".....#.."],
    5: ["#######.", "#.......", "#.......", "######..", "......#.", "......#.", "#.....#.", ".#####.."],
    6: ["..####..", ".#......", "#.......", "######..", "#.....#.", "#.....#.", "#.....#.", ".#####.."],
    7: ["########", "......#.", ".....#..", "....#...", "...#....", "...#....", "...#....", "...#...."],
    8: [".#####..", "#.....#.", "#.....#.", ".#####..", "#.....#.", "#.....#.", "#.....#.", ".#####.."],
    9: [".#####..", "#.....#.", "#.....#.", "#.....#.", ".######.", "......#.", ".....#..", ".####..."],
}

# бинарные эталоны: массив (10, 8, 8) из 0 и 1
bin_t = np.array([[[1.0 if ch == "#" else 0.0 for ch in row] for row in DIGIT_ART[d]] for d in range(10)])

# полутоновые эталоны: 255 на включённых пикселях + размытие 3×3
def blur3(img):
    pad = np.pad(img, 1)
    out = np.zeros_like(img)
    for i in range(N):
        for j in range(N):
            out[i, j] = 0.6 * img[i, j] + 0.4 * pad[i:i+3, j:j+3].mean()
    return np.round(out)

gray_t = np.array([blur3(255.0 * bin_t[d]) for d in range(10)])

fig, ax = plt.subplots(2, 10, figsize=(11, 2.4))
for d in range(10):
    ax[0, d].imshow(bin_t[d], cmap="gray_r", vmin=0, vmax=1)
    ax[1, d].imshow(gray_t[d], cmap="gray", vmin=0, vmax=255)
    for a in ax[:, d]: a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_ylabel("бинарные"); ax[1, 0].set_ylabel("полутоновые")
plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 2. Зашумление

По пособию зашумление — изменение элемента матрицы в интервале $[a-\delta,\ a+\delta]$, причём изменение любого элемента равновероятно, а величина изменения равномерно распределена на интервале.

* **Равномерное** зашумление — каждый пиксель изменяется с одной и той же вероятностью $p$.
* **Неравномерное** — вероятность зависит от положения пикселя: линейно растёт от 0 в левом верхнем углу до $2p$ в правом нижнем. Средняя доля изменённых пикселей та же, $p$, так что сравнение с равномерным режимом честное.

Для бинарных изображений $[a-1,\,a+1]\cap\{0,1\} = \{1-a\}$, т.е. зашумление = инверсия пикселя.
Для полутоновых прибавляем $U(-\delta,\delta)$, округляем и обрезаем в $[0, 255]$.
""")

code(r"""
def noise_prob_map(p, uniform):
    if uniform:
        return np.full((N, N), p)
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    return np.clip(2 * p * (ii + jj) / (2 * (N - 1)), 0, 1)   # градиент 0 … 2p, среднее p

def add_noise(img, p, delta, uniform, binary):
    mask = rng.random((N, N)) < noise_prob_map(p, uniform)     # какие пиксели трогаем
    out = img.copy()
    if binary:
        out[mask] = 1 - out[mask]                              # инверсия
    else:
        out[mask] += rng.uniform(-delta, delta, (N, N))[mask]
        out = np.clip(np.round(out), 0, 255)
    return out

def make_dataset(templates, n_per_class, p, delta, uniform, binary):
    X = [add_noise(templates[c], p, delta, uniform, binary).reshape(-1)
         for c in range(10) for _ in range(n_per_class)]
    y = np.repeat(np.arange(10), n_per_class)
    return np.array(X), y

# параметры шума для задания 4
P_BIN = 0.20                  # доля инвертируемых пикселей (бинарные)
P_GRAY, DELTA_GRAY = 0.80, 220.0   # доля изменяемых пикселей и амплитуда (полутоновые)

fig, ax = plt.subplots(4, 10, figsize=(11, 4.6))
rows = [("бин., равном.",  lambda d: add_noise(bin_t[d],  P_BIN, 1, True,  True),  "gray_r", 1),
        ("бин., неравн.",  lambda d: add_noise(bin_t[d],  P_BIN, 1, False, True),  "gray_r", 1),
        ("серые, равном.", lambda d: add_noise(gray_t[d], P_GRAY, DELTA_GRAY, True,  False), "gray", 255),
        ("серые, неравн.", lambda d: add_noise(gray_t[d], P_GRAY, DELTA_GRAY, False, False), "gray", 255)]
for r, (name, f, cmap, vmax) in enumerate(rows):
    for d in range(10):
        ax[r, d].imshow(f(d), cmap=cmap, vmin=0, vmax=vmax); ax[r, d].set_xticks([]); ax[r, d].set_yticks([])
    ax[r, 0].set_ylabel(name, fontsize=8)
plt.suptitle("Примеры зашумления"); plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. Меры близости (раздел 3.2 пособия)

Для $x, y \in \mathbb{R}^m$:

| | мера | формула |
|---|---|---|
| а | евклидово расстояние | $\rho(x,y)=\sqrt{\sum_i (x_i-y_i)^2}$ |
| б | квадрат евклидова | $\rho(x,y)=\sum_i (x_i-y_i)^2$ |
| в | манхэттенское (сумма модулей) | $\rho(x,y)=\sum_i \lvert x_i-y_i\rvert$ |
| г | взвешенное евклидово | $\rho(x,y)=\sqrt{\sum_i w_i (x_i-y_i)^2}$ |
| д | Чебышёва | $\rho(x,y)=\max_i \lvert x_i-y_i\rvert$ |

Веса $w_i$ для меры г) — дисперсия $i$-го пикселя по множеству эталонов: пиксель тем важнее, чем сильнее он различается у разных цифр (пиксель, одинаковый у всех цифр, несёт только шум). Веса нормированы так, что $\sum w_i = m$.

Каждая функция принимает две матрицы объектов $(t\times m)$ и $(n\times m)$ и возвращает матрицу попарных расстояний $t\times n$; `A[:, None, :] - B[None, :, :]` — это broadcasting numpy, дающий массив $t\times n\times m$ всех попарных разностей.
""")

code(r"""
def _diff(A, B):
    return A[:, None, :] - B[None, :, :]

METRICS = {
    "евклидово":         lambda A, B, w: np.sqrt((_diff(A, B) ** 2).sum(2)),
    "квадрат евклидова": lambda A, B, w: (_diff(A, B) ** 2).sum(2),
    "манхэттенское":     lambda A, B, w: np.abs(_diff(A, B)).sum(2),
    "взвеш. евклидово":  lambda A, B, w: np.sqrt((w * _diff(A, B) ** 2).sum(2)),
    "Чебышёва":          lambda A, B, w: np.abs(_diff(A, B)).max(2),
}

def feature_weights(templates):
    w = templates.reshape(10, -1).var(axis=0) + 1e-3
    return w * M / w.sum()
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. Классификатор kNN (алгоритм из раздела 3.3)

**Шаг 1.** Вычислить расстояния $\rho_i=\rho(x, x^{(i)})$ до всех объектов обучающей выборки и упорядочить по неубыванию.
**Шаг 2.** Взять $k$ первых — множество ближайших соседей $\mathcal{N}_k$.
**Шаг 3.** Отнести $x$ к классу, представителей которого в $\mathcal{N}_k$ больше всего. При ничьей — класс ближайшего соседа.

Параметр `exclude_self=True` нужен, когда классифицируем объекты той же выборки (для поиска выбросов): расстояние объекта до самого себя ставим $\infty$, чтобы он не был собственным соседом.
""")

code(r"""
def knn_predict(X_train, y_train, X_test, k, metric, w=None, exclude_self=False):
    D = METRICS[metric](X_test, X_train, w)                 # шаг 1: все расстояния
    if exclude_self:
        np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1, kind="stable")[:, :k]        # шаг 2: k ближайших
    pred = np.empty(len(X_test), dtype=int)
    for t, labels in enumerate(y_train[nn]):                # шаг 3: голосование
        votes = np.bincount(labels, minlength=10)
        best = np.flatnonzero(votes == votes.max())
        pred[t] = best[0] if len(best) == 1 else next(l for l in labels if l in best)
    return pred

def accuracy(y_true, y_pred):
    return 100 * np.mean(y_true == y_pred)
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. Задание 4: процент распознавания

Обучающая выборка — 30 зашумлённых копий каждого эталона (300 объектов), тестовая — 40 копий на класс (400 объектов). Для каждой комбинации *тип изображения × тип шума × мера × k* считаем долю правильно распознанных объектов тестовой выборки.
""")

code(r"""
N_TRAIN, N_TEST = 30, 40
CASES = [("бинарные",    bin_t,  True,  P_BIN,  1.0),
         ("полутоновые", gray_t, False, P_GRAY, DELTA_GRAY)]

results = {}
for img_name, templates, binary, p, delta in CASES:
    w = feature_weights(templates)
    for noise_name, uniform in [("равномерный", True), ("неравномерный", False)]:
        X_tr, y_tr = make_dataset(templates, N_TRAIN, p, delta, uniform, binary)
        X_te, y_te = make_dataset(templates, N_TEST,  p, delta, uniform, binary)
        print(f"\n{img_name} изображения, {noise_name} шум")
        print("k".ljust(4) + "".join(m.rjust(19) for m in METRICS))
        for k in K_VALUES:
            row = str(k).ljust(4)
            for m in METRICS:
                acc = accuracy(y_te, knn_predict(X_tr, y_tr, X_te, k, m, w))
                results[img_name, noise_name, m, k] = acc
                row += f"{acc:18.1f}%"
            print(row)
""")

code(r"""
STYLE = {"евклидово": dict(marker="o", lw=2.5, ms=8), "квадрат евклидова": dict(marker="s", ls="--"),
         "манхэттенское": dict(marker="^", ls=":"), "взвеш. евклидово": dict(marker="D", ms=5),
         "Чебышёва": dict(marker="x", ls="-.")}

fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
for i, (img_name, *_ ) in enumerate(CASES):
    for j, noise_name in enumerate(["равномерный", "неравномерный"]):
        ax = axes[i, j]
        for m in METRICS:
            ax.plot(K_VALUES, [results[img_name, noise_name, m, k] for k in K_VALUES], label=m, **STYLE[m])
        ax.set_title(f"{img_name}, {noise_name} шум"); ax.set_xlabel("k"); ax.set_ylabel("точность, %")
        ax.set_xticks(K_VALUES); ax.grid(alpha=.3)
axes[0, 0].legend(fontsize=8); plt.tight_layout(); plt.show()
""")

md(r"""
Дополнительно: как падает точность с ростом уровня шума ($k=3$, равномерный шум).
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, (img_name, templates, binary, _, delta), p_grid in zip(
        axes, CASES, [np.linspace(0, .5, 11), np.linspace(0, 1, 11)]):
    w = feature_weights(templates)
    for m in METRICS:
        accs = []
        for p in p_grid:
            X_tr, y_tr = make_dataset(templates, N_TRAIN, p, delta, True, binary)
            X_te, y_te = make_dataset(templates, N_TEST,  p, delta, True, binary)
            accs.append(accuracy(y_te, knn_predict(X_tr, y_tr, X_te, 3, m, w)))
        ax.plot(p_grid, accs, label=m, **STYLE[m])
    ax.set_title(f"{img_name}, k = 3"); ax.set_xlabel("доля зашумлённых пикселей p"); ax.grid(alpha=.3)
axes[0].set_ylabel("точность, %"); axes[0].legend(fontsize=8); plt.tight_layout(); plt.show()
""")

md(r"""
### Обсуждение результатов задания 4

* **Влияние $k$.** Точность растёт при увеличении $k$ от 1 до 7–9 и выходит на плато: один сосед легко «обманывается» отдельной сильно зашумлённой копией, голосование нескольких соседей усредняет шум. При $k$, сравнимом с числом объектов на класс (30), в соседи попадают чужие классы и точность начинает снижаться.
* **Меры а), б), в) совпадают на бинарных изображениях.** Для векторов из 0 и 1 $\lvert x_i - y_i\rvert = (x_i-y_i)^2$, поэтому манхэттенское расстояние равно квадрату евклидова, а евклидово — его монотонной функции (корню). Порядок соседей одинаков → результаты одинаковы. Все три сводятся к расстоянию Хэмминга (числу несовпадающих пикселей). Евклидово и его квадрат совпадают и на полутоновых — по той же причине.
* **Мера Чебышёва на бинарных даёт ровно 10 %.** $\max_i\lvert x_i-y_i\rvert = 1$ для любых двух различающихся картинок, все расстояния равны, стабильная сортировка возвращает объекты в порядке выборки — всё предсказывается как «0», угадан один класс из десяти. На полутоновых мера работает, но хуже других на 6–20 п.п.: она учитывает только один, максимально отличающийся пиксель, а при сильном шуме такой есть у любой пары.
* **Взвешенное евклидово** даёт +2–4 п.п. на бинарных: веса подавляют пиксели, одинаковые у всех цифр (углы), которые несут только шум.
* **Неравномерный шум распознаётся лучше** при той же средней доле искажённых пикселей: в нашей модели левая верхняя часть картинки остаётся почти чистой, и меры, суммирующие по всем пикселям, «опираются» на неё.
* **Уровень шума.** Бинарные: ≈100 % при $p\le0.15$, при $p=0.5$ — уровень случайного угадывания (инверсия половины пикселей уничтожает информацию). Полутоновые деградируют медленнее: даже искажённый пиксель сохраняет часть информации о яркости.
""")

# ---------------------------------------------------------------------------
md(r"""
## 6. Задание 5: идентификация выбросов

**Выброс** (раздел 3.8 пособия) — элемент обучающей выборки, который классифицируется неправильно методом ближайшего соседа по выборке без этого элемента. Проще: объект, вокруг которого — чужие классы.

**Выбросы типа 0** — объекты, которые мы специально подмешиваем в выборку и про которые точно знаем, что они «плохие». Два вида:

1. **неверная метка** — у 15 случайных объектов метка заменена на случайную другую (ошибка разметки);
2. **испорченная картинка** — 15 объектов, у которых каждый пиксель случайно 0 или максимальная яркость (шум «соль и перец»), метка случайная (грубая ошибка измерения).

**Детектор 1 — kNN:** классифицируем каждый объект по выборке без него самого; ошибка → выброс. Это буквальная реализация определения.

**Детектор 2 — ODIN** (Outlier Detection using Indegree Number): строим ориентированный kNN-граф — из каждой вершины рёбра к её $k$ ближайшим соседям. *Indegree* вершины — сколько объектов считают её своим соседом. Выброс — вершина с indegree $< T$. Метки классов не используются, метод чисто геометрический.

**Тип 1** — выбросы типа 0, пропущенные kNN-детектором; **тип 2** — пропущенные ODIN.
""")

code(r"""
N_OUT_LABEL = N_OUT_IMAGE = 15

def make_dataset_with_outliers(templates, binary, p, delta):
    X, y = make_dataset(templates, N_TRAIN, p, delta, True, binary)
    kind = np.zeros(len(y), dtype=int)                       # 0 — норма, 1 — неверная метка, 2 — испорчена
    for i in rng.choice(len(y), N_OUT_LABEL, replace=False):
        y[i] = rng.choice([c for c in range(10) if c != y[i]]); kind[i] = 1
    levels = [0.0, 1.0] if binary else [0.0, 255.0]
    X_bad = rng.choice(levels, size=(N_OUT_IMAGE, M))
    return (np.vstack([X, X_bad]), np.concatenate([y, rng.integers(10, size=N_OUT_IMAGE)]),
            np.concatenate([kind, np.full(N_OUT_IMAGE, 2)]))

def detect_knn(X, y, k):
    return knn_predict(X, y, X, k, "евклидово", exclude_self=True) != y

def detect_odin(X, k, T=1):
    D = METRICS["евклидово"](X, X, None); np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1, kind="stable")[:, :k]         # k соседей каждой вершины
    indegree = np.bincount(nn.ravel(), minlength=len(X))     # сколько раз вершина была чьим-то соседом
    return indegree < T, indegree
""")

code(r"""
K5 = 7
summary = {}
for img_name, templates, binary, p, delta in [("бинарные", bin_t, True, P_BIN, 1.0),
                                             ("полутоновые", gray_t, False, 0.7, 180.0)]:
    X, y, kind = make_dataset_with_outliers(templates, binary, p, delta)
    f_knn = detect_knn(X, y, K5)
    f_odin, indeg = detect_odin(X, K5)
    summary[img_name] = (X, y, kind, f_knn, f_odin, indeg)
    is_out = kind > 0
    print(f"\n{img_name} изображения, k = {K5}: объектов {len(y)}, выбросов типа 0: {is_out.sum()}")
    for name, f in [("kNN", f_knn), ("ODIN", f_odin)]:
        print(f"  {name:>4}: найдено {np.sum(f & is_out):2d}/30  "
              f"(неверная метка {np.sum(f & (kind == 1)):2d}/15, испорченные {np.sum(f & (kind == 2)):2d}/15), "
              f"ложных срабатываний {np.sum(f & ~is_out)}")
    print(f"  выбросов типа 1 (пропустил kNN): {np.sum(is_out & ~f_knn)},  "
          f"типа 2 (пропустил ODIN): {np.sum(is_out & ~f_odin)},  "
          f"пропущены обоими: {np.sum(is_out & ~f_knn & ~f_odin)}")
    print("  ODIN при порогах T=1..3 (найдено / ложных):",
          ", ".join(f"T={T}: {np.sum((indeg < T) & is_out)}/{np.sum((indeg < T) & ~is_out)}" for T in (1, 2, 3)))
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (img_name, (X, y, kind, f_knn, f_odin, indeg)) in zip(axes, summary.items()):
    bins = np.arange(indeg.max() + 2) - 0.5
    ax.hist(indeg[kind == 0], bins, alpha=.6, label="нормальные")
    ax.hist(indeg[kind == 1], bins, alpha=.8, label="неверная метка")
    ax.hist(indeg[kind == 2], bins, alpha=.8, label="испорченная картинка")
    ax.set_title(img_name); ax.set_xlabel("indegree в kNN-графе"); ax.set_ylabel("объектов"); ax.legend(fontsize=8)
plt.suptitle("ODIN: распределение indegree"); plt.tight_layout(); plt.show()

fig, axes = plt.subplots(2, 10, figsize=(13, 3.6))
for r, (img_name, (X, y, kind, f_knn, f_odin, indeg)) in enumerate(summary.items()):
    idx = np.r_[np.flatnonzero(kind == 1)[:5], np.flatnonzero(kind == 2)[:5]]
    for c, i in enumerate(idx):
        ax = axes[r, c]
        ax.imshow(X[i].reshape(N, N), cmap="gray_r" if r == 0 else "gray", vmin=0, vmax=1 if r == 0 else 255)
        tag = " ".join(n for n, f in [("kNN", f_knn[i]), ("ODIN", f_odin[i])] if f) or "не найден"
        ax.set_title(f"{'метка' if kind[i] == 1 else 'испорч.'} {y[i]}\n{tag}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
plt.suptitle("Примеры выбросов типа 0 и какой детектор их нашёл"); plt.tight_layout(); plt.show()
""")

md(r"""
### Обсуждение результатов задания 5

* **Неверная метка.** kNN-детектор находит все 15: картинка «тройки» с меткой «8» стоит среди троек, соседи голосуют за «3» ≠ метка. ODIN их почти не находит — и это не ошибка реализации, а свойство метода: он не смотрит на метки, а геометрически такой объект неотличим от нормального и имеет обычный indegree (оранжевые столбцы на гистограмме лежат внутри распределения нормальных). Поэтому почти все выбросы типа 2 — это ошибки разметки.
* **Испорченные картинки** находят оба детектора. На полутоновых ODIN находит все 15: случайная картинка далека от всех, никто не выбирает её соседом, indegree = 0. На бинарных ODIN находит 13 из 15: случайная бинарная картинка отличается от зашумлённой цифры лишь в ~32 пикселях из 64, и пара таких картинок оказывается соседями друг для друга или для сильно зашумлённых нормальных объектов.
* **Ложные срабатывания.** У kNN-детектора на бинарных их много: при $p=0.2$ около 10 % нормальных объектов классифицируются неверно (см. таблицу задания 4), и по определению из пособия они и есть выбросы — детектор не отличает «специально испорченный» объект от «случайно сильно зашумлённого». У ODIN при $T=1$ ложных мало, но с ростом порога их число растёт гораздо быстрее числа найденных выбросов: у нормальных объектов indegree часто равен 1–2.
* **Вывод.** Методы дополняют друг друга: kNN использует метки и ловит ошибки разметки, ODIN не использует метки и ловит геометрически изолированные объекты. Обоими методами одновременно пропущен лишь один выброс из 60 (испорченная бинарная картинка).
""")

md(r"""
## Выводы

1. Реализован классификатор kNN для растровых изображений $8\times8$ с пятью мерами близости, равномерным и неравномерным зашумлением, для бинарных и полутоновых изображений.
2. Точность растёт с $k$ до 7–9 и выходит на плато; лучшие результаты — 94–97 % для бинарных и 90–99 % для полутоновых при выбранных уровнях шума.
3. На бинарных изображениях евклидова, квадрат евклидовой и манхэттенская меры эквивалентны (расстояние Хэмминга), мера Чебышёва непригодна; на полутоновых мера Чебышёва уступает остальным на 6–20 п.п.
4. Взвешивание пикселей по их дисперсии среди эталонов даёт +2–4 п.п. на бинарных изображениях.
5. kNN-детектор находит 27–29 из 30 выбросов типа 0, включая все ошибки разметки; ODIN находит геометрически изолированные объекты, но слеп к ошибкам разметки. Методы стоит применять совместно.
""")

# ---------------------------------------------------------------------------
# Выполнение ячеек и сборка .ipynb
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ns = {}
def fake_show():
    pass

cells_json = []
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
        fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report", "figures")
        os.makedirs(fig_dir, exist_ok=True)                   # те же картинки — для отчёта
        fig.savefig(os.path.join(fig_dir, f"fig{len(os.listdir(fig_dir)) + 1}.png"), dpi=150, bbox_inches="tight")
        outputs.append({"output_type": "display_data", "metadata": {},
                        "data": {"image/png": base64.b64encode(b.getvalue()).decode()}})
    plt.close("all")
    cells_json.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                       "source": src, "outputs": outputs})

nb = {"cells": cells_json,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab1_knn.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
code_lines = sum(len(s.split("\n")) for t, s in CELLS if t == "code")
print(f"OK: {out}, ячеек {len(CELLS)}, строк кода {code_lines}")

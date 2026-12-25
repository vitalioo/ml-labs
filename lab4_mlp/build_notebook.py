# -*- coding: utf-8 -*-
"""Собирает lab4_mlp.ipynb: выполняет ячейки и сохраняет ноутбук вместе с выводами и картинками."""
import base64
import contextlib
import io
import json
import time
from pathlib import Path

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip("\n")))


def code(s):
    CELLS.append(("code", s.strip("\n")))


# ---------------------------------------------------------------------------
md(r"""
# Лабораторная работа № 4. Многослойный перцептрон для решения задачи регрессии

Задание 11 со стр. 115–116 пособия А. В. Пролубникова «Машинное обучение. Нейронные сети» (НГУ, 2025).

**Задание 11.** Реализуйте программно восстановление функциональной зависимости с помощью многослойного перцептрона с одним и двумя слоями и количеством скрытых узлов в каждом из слоёв от одного до трёх. Для этого

а) в качестве распознаваемых функциональных зависимостей используйте следующие: $y=\cos(2\pi x)$, $y=5x^3+x^2+5$, $y=x\sin(2\pi x)$, $x\in[0,1]$;

б) сгенерируйте выборку, моделируя ошибку измерения как нормально распределённую случайную величину, и проведите процедуру кросс-валидации для определения наилучшего для распознавания количества слоёв и скрытых узлов в них.

## Теория (раздел 5 пособия)

**Многослойный перцептрон (5.2).** Вход $x$ проходит через несколько слоёв. В каждом слое сначала считаются линейные комбинации выходов предыдущего слоя
$$a_j^{(k)}=w_{j0}^{(k)}+\sum_i w_{ji}^{(k)}z_i^{(k-1)},\qquad (4)$$
затем к ним применяется дифференцируемая функция активации
$$z_j^{(k)}=h\bigl(a_j^{(k)}\bigr).\qquad (5)$$
Здесь $w_{ji}$ — веса, $w_{j0}$ — смещения, $z^{(0)}=x$. Для задачи регрессии на выходном слое функция активации не применяется: $\tilde f(w,x)=a_1^{(\text{вых})}$ (стр. 99). Слоем называют набор нейронов с обучаемыми входными весами; входной слой не считается. В задании «слой» — это **скрытый** слой: сеть с одним скрытым слоем из $M_1$ нейронов задаёт функцию
$$\tilde f(w,x)=w_{0}^{(2)}+\sum_{j=1}^{M_1}w_{j}^{(2)}\,h\bigl(w_{j1}^{(1)}x+w_{j0}^{(1)}\bigr),$$
а с двумя скрытыми слоями — композицию двух таких преобразований и выходного линейного узла.

**Функция активации (5.3).** Берём гиперболический тангенс $h(a)=\tanh a$ — сигмоидальная функция со значениями в $(-1,1)$. Его производная выражается через сам тангенс: $h'(a)=1-\tanh^2 a$ — при обратном распространении не нужно ничего пересчитывать (задание 8).

**Функция ошибки и градиентный спуск (5.4).**
$$E(w)=\sum_{n=1}^{N}E_n(w),\qquad E_n(w)=\tfrac12\bigl(\tilde f(w,x^{(n)})-y^{(n)}\bigr)^2,\qquad (10)$$
$$w^{(k+1)}=w^{(k)}-\eta\,\nabla E\bigl(w^{(k)}\bigr).\qquad (11)$$
$E(w)$ не выпуклая и имеет много локальных минимумов, поэтому пособие предлагает **$T$ этапов обучения**: на каждом этапе веса заново выбираются случайно, выполняется $K$ шагов спуска (11), а в конце берётся этап с наименьшей $E$.

**Обратное распространение ошибки (5.5.2).** Градиент считается за два прохода. Прямой проход: по (4), (5) вычисляем все $a_j$, $z_j$ и выход. Обратный проход: для выходного узла
$$\delta_1=\frac{\partial E_n}{\partial a_1}=\tilde f(w,x^{(n)})-y^{(n)},$$
для скрытых узлов — от последнего слоя к первому
$$\delta_j=h'(a_j)\sum_k \delta_k w_{jk},\qquad (17)$$
и затем $\dfrac{\partial E_n}{\partial w_{ij}}=\delta_j z_i$ (15). Проверить реализацию можно центральными разностями (5.5.1): $\dfrac{\partial E}{\partial w_i}\approx\dfrac{E(w_i+\delta)-E(w_i-\delta)}{2\delta}$.

**Аппроксимационные возможности (5.7).** По универсальной теореме аппроксимации сеть с одним скрытым слоем сигмоидальных нейронов может сколь угодно точно приблизить любую непрерывную функцию на отрезке — если нейронов достаточно. У нас нейронов от одного до трёх, поэтому важно, *сколько* их нужно для каждой функции.

**Кросс-валидация (4.6).** Обучающая выборка случайно делится на $K$ частей; $K$ раз сеть обучается на $K-1$ частях и проверяется на оставшейся. Средняя ошибка на проверочных частях оценивает качество архитектуры без отдельной тестовой выборки; выбираем архитектуру с наименьшей оценкой.

### Решения, принятые в работе

* **Архитектуры.** Один скрытый слой с 1, 2, 3 нейронами и два скрытых слоя со всеми парами $(M_1,M_2)$, $M_1,M_2\in\{1,2,3\}$, — всего 12 сетей. Запись `2-3` означает «2 нейрона в первом скрытом слое, 3 во втором». Активация скрытых узлов — $\tanh$, выход — линейный.
* **Выборка.** $x\sim U[0,1]$, $y=f(x)+\varepsilon$, $\varepsilon\sim\mathcal N(0,\sigma^2)$, $\sigma$ = 10 % размаха функции на $[0,1]$. Обучающая выборка — 30 точек, тестовая — 500 точек из того же распределения; тестовая в обучении и выборе архитектуры не участвует, она нужна только для проверки.
* **Мера качества** — $\mathrm{RMSE}=\sqrt{2E/N}$, корень из средней квадратичной ошибки (как в лабораторной 2). Её «идеальное» значение на тестовой выборке равно $\sigma$: шум предсказать нельзя. Дополнительно считаем отклонение сети от истинной функции на сетке из 400 точек — насколько красная кривая отличается от зелёной.
* **Масштабирование.** Вход переводится в $t=2x-1\in[-1,1]$, выход стандартизуется: из $y$ вычитается среднее и результат делится на стандартное отклонение (по обучающей части). После предсказания делается обратный перевод. Сеть от этого не меняется — это та же функция в других единицах, — но спуск с одним $\eta$ одинаково хорошо работает для $\cos$ (значения около 0) и для $5x^3+x^2+5$ (значения от 5 до 11).
* **Обучение** — полный градиентный спуск (11) по всей обучающей выборке, $\eta=0{,}3$, $K=5000$ шагов, $T=5$ этапов со случайными начальными весами, выбирается этап с наименьшей ошибкой на обучающих точках. Градиент берётся от средней ошибки $E/N$: это та же формула (11) с шагом $\eta/N$, но $\eta$ не надо менять при другом $N$. Критерий остановки $E\le\delta$ из пособия не используется: при шуме ошибка не может опуститься ниже уровня шума, поэтому выполняются все $K$ шагов.
* **Кросс-валидация** — 5 частей по 6 точек; для каждой из 12 архитектур выполняется полная процедура обучения (5 этапов) на 24 точках и проверка на 6. Все архитектуры проверяются на одном и том же разбиении.
* **Векторизация.** Много одинаковых по устройству сетей (этапы обучения, части кросс-валидации, разные выборки) обучаются одновременно: у всех массивов весов первая ось — номер сети. Это то же самое, что цикл по сетям, только быстрее; сети друг на друга не влияют.
* Случайность зафиксирована (`SEED = 42`), все результаты воспроизводимы. Нужны только NumPy и Matplotlib.
""")

code(r"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

SEED = 42
N_TRAIN, N_TEST = 30, 500        # размер обучающей и тестовой выборок
NOISE_FRAC = 0.10                # σ шума = 10 % размаха функции на [0, 1]
ARCHS = [(1,), (2,), (3,),                       # один скрытый слой
         (1, 1), (1, 2), (1, 3), (2, 1), (2, 2),  # два скрытых слоя
         (2, 3), (3, 1), (3, 2), (3, 3)]
ETA = 0.3                        # коэффициент обучения η в формуле (11)
ITERS = 5000                     # K — число шагов градиентного спуска на одном этапе
T_STAGES = 5                     # T — число этапов обучения (случайных стартов)
K_FOLDS = 5                      # число частей в кросс-валидации

HERE = Path.cwd() if Path.cwd().name == 'lab4_mlp' else Path.cwd() / 'lab4_mlp'
FIG_DIR = HERE / 'report' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

def show_figure(name):
    # сохраняет рисунок для отчёта и показывает его в ноутбуке
    plt.savefig(FIG_DIR / name, dpi=150, bbox_inches='tight')
    plt.show()

def rmse(pred, y):
    # корень из средней квадратичной ошибки = sqrt(2E/N)
    return float(np.sqrt(np.mean((pred - y) ** 2)))

def arch_name(hidden):
    # (2, 3) -> '2-3'
    return '-'.join(map(str, hidden))
""")

# ---------------------------------------------------------------------------
md(r"""
## 1. Генерация выборок (задание 11, пункты а и б)

Для каждой функции своя пара выборок: обучающая (30 точек) и тестовая (500 точек). Шум нормальный, $\sigma$ — 10 % размаха функции: так шум одинаково заметен и для $\cos 2\pi x$ (значения от −1 до 1), и для $5x^3+x^2+5$ (от 5 до 11).
""")

code(r"""
FUNCS = {   # имя -> (функция, подпись для графиков)
    'cos 2πx':   (lambda x: np.cos(2 * np.pi * x),     r'$y=\cos 2\pi x$'),
    '5x³+x²+5':  (lambda x: 5 * x**3 + x**2 + 5,        r'$y=5x^3+x^2+5$'),
    'x·sin 2πx': (lambda x: x * np.sin(2 * np.pi * x), r'$y=x\sin 2\pi x$'),
}
GRID = np.linspace(0, 1, 400)    # сетка для рисования кривых и сравнения с истинной функцией

def noise_sigma(f):
    # σ = NOISE_FRAC × (max f − min f) на [0, 1]
    v = f(np.linspace(0, 1, 10001))
    return NOISE_FRAC * (v.max() - v.min())

def make_sample(f, n, sigma, rng):
    # x ~ U[0, 1], y = f(x) + ε, ε ~ N(0, σ²)
    x = rng.uniform(0, 1, n)
    return x, f(x) + rng.normal(0, sigma, n)

DATA = {}
for i, (name, (f, label)) in enumerate(FUNCS.items()):
    rng = np.random.default_rng(SEED + i)
    sigma = noise_sigma(f)
    x_tr, y_tr = make_sample(f, N_TRAIN, sigma, rng)
    x_te, y_te = make_sample(f, N_TEST, sigma, rng)
    DATA[name] = dict(f=f, label=label, sigma=sigma, x_tr=x_tr, y_tr=y_tr, x_te=x_te, y_te=y_te)

for name, d in DATA.items():
    print(f"{name:10s}: размах функции {d['sigma'] / NOISE_FRAC:.3f}, σ шума = {d['sigma']:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (name, d) in zip(axes, DATA.items()):
    ax.plot(GRID, d['f'](GRID), 'g-', lw=2, label='истинная функция')
    ax.plot(d['x_te'], d['y_te'], '.', color='0.6', ms=2, label=f'тестовая, {N_TEST} точек')
    ax.plot(d['x_tr'], d['y_tr'], 'bo', ms=5, label=f'обучающая, {N_TRAIN} точек')
    ax.set_title(f"{d['label']},  σ = {d['sigma']:.3g}"); ax.set_xlabel('x')
axes[0].legend(fontsize=8)
plt.tight_layout(); show_figure('fig1_data.png')
""")

# ---------------------------------------------------------------------------
md(r"""
## 2. Многослойный перцептрон и обратное распространение ошибки

* `init_params` — случайные начальные веса: для каждого слоя матрица весов `W` (входы × нейроны) и строка смещений `b`. Веса первого слоя берутся с разбросом около 2, чтобы «ступеньки» $\tanh$ с самого начала оказались внутри отрезка $t\in[-1,1]$, а не далеко за ним.
* `forward` — прямой проход по формулам (4), (5): `A = Z @ W + b`, затем `tanh` во всех слоях, кроме выходного. Возвращает список выходов всех слоёв — они нужны для обратного прохода.
* `backward` — обратный проход: $\delta$ выходного узла равна ошибке предсказания, градиент по весам слоя — $z^\top\delta$ (формула (15)), $\delta$ предыдущего слоя — $(\delta W^\top)\cdot(1-z^2)$ (формула (17) с $\tanh' = 1-\tanh^2$).
* `mask` — какие точки участвуют в ошибке (1) и какие нет (0). Для обычного обучения все единицы; в кросс-валидации нулями отмечается проверочная часть — так одна функция обслуживает все случаи.
* Первая ось всех массивов — номер сети: так одновременно обучаются несколько независимых сетей одной архитектуры.
""")

code(r"""
def init_params(sizes, R, rng):
    # sizes = (1, M1, [M2,] 1); R — сколько независимых сетей создать сразу
    params = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        W = rng.normal(0, 2 / np.sqrt(n_in), (R, n_in, n_out))   # веса w_ji
        b = rng.normal(0, 1, (R, 1, n_out))                       # смещения w_j0
        params.append([W, b])
    return params

def forward(params, X):
    # прямой проход: a = z·W + b (4), z = tanh(a) (5); на выходе tanh нет (регрессия)
    Z = [X]
    for k, (W, b) in enumerate(params):
        A = Z[-1] @ W + b
        Z.append(A if k == len(params) - 1 else np.tanh(A))
    return Z

def backward(params, Z, Y, mask):
    # обратный проход: градиент средней ошибки E/N по всем весам и смещениям
    n = mask.sum(axis=1)[:, None, None]
    delta = mask[:, :, None] * (Z[-1] - Y) / n          # δ выходного узла = f̃ − y
    grads = [None] * len(params)
    for k in range(len(params) - 1, -1, -1):
        W, b = params[k]
        z_prev = np.broadcast_to(Z[k], (W.shape[0],) + Z[k].shape[1:])
        grads[k] = [np.swapaxes(z_prev, 1, 2) @ delta,   # ∂E/∂w_ij = δ_j · z_i  (15)
                    delta.sum(axis=1, keepdims=True)]    # смещение: вход z = 1
        if k > 0:
            delta = (delta @ np.swapaxes(W, 1, 2)) * (1 - Z[k] ** 2)   # формула (17)
    return grads

def error(params, X, Y, mask):
    # средняя ошибка E/N по точкам с mask = 1, для каждой сети отдельно
    out = forward(params, X)[-1][:, :, 0]
    return 0.5 * np.sum(mask * (out - Y[:, :, 0]) ** 2, axis=1) / mask.sum(axis=1)

def scale_x(x):
    # x ∈ [0, 1] -> t = 2x − 1 ∈ [−1, 1], форма (..., N, 1)
    return (2 * x - 1)[..., None]

def param_count(hidden):
    # число весов вместе со смещениями
    sizes = (1,) + tuple(hidden) + (1,)
    return sum((a + 1) * b for a, b in zip(sizes[:-1], sizes[1:]))

print('архитектура | скрытых слоёв | параметров (весов и смещений)')
for h in ARCHS:
    print(f"{arch_name(h):>11s} | {len(h):13d} | {param_count(h):3d}")
""")

md(r"""
### 2.1. Проверка обратного распространения

Пособие (конец 5.5.1) советует проверять реализацию обратного распространения приближённым вычислением производных. Для четырёх архитектур со случайными весами сравниваем градиент из `backward` с центральными разностями $\bigl(E(w_i+h)-E(w_i-h)\bigr)/2h$, $h=10^{-6}$, по каждому весу.
""")

code(r"""
def numeric_gradient(params, X, Y, mask, h=1e-6):
    # приближённый градиент центральными разностями (раздел 5.5.1):
    # по очереди сдвигаем каждый вес на +h и −h и смотрим, как меняется ошибка
    grad = []
    for W, b in params:
        for arr in (W, b):
            for idx in np.ndindex(arr.shape):
                old = arr[idx]
                arr[idx] = old + h; e_plus = error(params, X, Y, mask)[0]
                arr[idx] = old - h; e_minus = error(params, X, Y, mask)[0]
                arr[idx] = old                                  # возвращаем вес на место
                grad.append((e_plus - e_minus) / (2 * h))
    return np.array(grad)

def flat_gradient(grads):
    # градиент из backward, вытянутый в один ряд в том же порядке, что и numeric_gradient
    return np.array([g[idx] for gW, gb in grads for g in (gW, gb) for idx in np.ndindex(g.shape)])

def compare_gradients(hidden, X, Y, mask, rng):
    # создаёт сеть со случайными весами и сравнивает два способа подсчёта градиента
    params = init_params((1,) + hidden + (1,), 1, rng)
    bp = flat_gradient(backward(params, forward(params, X), Y, mask))   # обратное распространение
    num = numeric_gradient(params, X, Y, mask)                           # центральные разности
    diff = np.abs(num - bp)
    rel = (diff / np.maximum(np.abs(num), 1e-8)).max()
    return dict(arch=arch_name(hidden), n=len(num), abs=float(diff.max()), rel=float(rel))

# 15 случайных точек функции sin 5x — только для проверки
rng = np.random.default_rng(0)
x = rng.uniform(0, 1, 15); X = scale_x(x)[None]; Y = np.sin(5 * x)[None, :, None]; M = np.ones((1, 15))
GRADCHECK = [compare_gradients(hidden, X, Y, M, rng) for hidden in [(1,), (3,), (2, 3), (3, 3)]]

print('Проверка градиента центральными разностями, h = 1e-6')
print('архитектура | параметров | max |обратное распр. − разности| | max относительное отклонение')
for g in GRADCHECK:
    print(f"{g['arch']:>11s} | {g['n']:10d} | {g['abs']:30.2e} | {g['rel']:.2e}")
""")

# ---------------------------------------------------------------------------
md(r"""
## 3. Обучение: этапы градиентного спуска (раздел 5.4)

`train` реализует алгоритм со стр. 106: $T$ этапов, на каждом — случайные начальные веса и $K$ шагов $w\leftarrow w-\eta\nabla E(w)$; результат — этап с наименьшей ошибкой на обучающих точках. Все $T$ этапов (а в кросс-валидации — ещё и все части) идут одновременно как независимые сети. `predict` переводит ответ сети обратно в исходные единицы $y$.

Ниже для иллюстрации — 10 этапов обучения сети `2-2` на функции $x\sin 2\pi x$: как падает ошибка на каждом этапе и какие кривые получаются в конце.
""")

code(r"""
def standardize(y, mask):
    # среднее и стандартное отклонение y — только по обучающим точкам (mask = 1)
    mu = (mask * y).sum(1) / mask.sum(1)
    sd = np.sqrt((mask * (y - mu[:, None]) ** 2).sum(1) / mask.sum(1))
    return mu, sd

def repeat_for_stages(x, y_scaled, mask, T):
    # каждая выборка повторяется T раз: одна копия = один этап обучения со своими начальными весами
    X = np.repeat(scale_x(x), T, axis=0)
    Y = np.repeat(y_scaled[..., None], T, axis=0)
    M = np.repeat(mask, T, axis=0)
    return X, Y, M

def gradient_step(params, grads, eta):
    # один шаг градиентного спуска, формула (11): w ← w − η·∇E
    for (W, b), (gW, gb) in zip(params, grads):
        W -= eta * gW
        b -= eta * gb

def gradient_descent(params, X, Y, mask, iters, eta, log_every=0):
    # iters шагов: прямой проход → обратный проход → шаг; веса меняются на месте.
    # Если log_every > 0, каждые log_every шагов запоминаем ошибку (для графика)
    history = []
    for it in range(iters):
        Z = forward(params, X)
        grads = backward(params, Z, Y, mask)
        gradient_step(params, grads, eta)
        if log_every and it % log_every == 0:
            history.append(error(params, X, Y, mask))
    return history

def pick_best_stage(params, X, Y, mask, G, T):
    # ошибка каждой сети в конце обучения; для каждой выборки оставляем этап с наименьшей ошибкой
    E_all = error(params, X, Y, mask).reshape(G, T)
    best = E_all.argmin(axis=1)
    pick = np.arange(G) * T + best                      # номер лучшей сети в общей «стопке»
    return [[W[pick], b[pick]] for W, b in params], E_all, best

def train(hidden, x, y, mask=None, T=T_STAGES, iters=ITERS, eta=ETA, seed=SEED, log_every=0):
    # обучение по разделу 5.4: T этапов со случайными весами, в каждом iters шагов спуска, берём лучший.
    # x, y: одна выборка (N,) или G выборок (G, N); mask: какие точки обучающие (1) / нет (0)
    x = np.atleast_2d(x); y = np.atleast_2d(y)
    G = x.shape[0]
    mask = np.ones_like(y) if mask is None else np.atleast_2d(mask).astype(float)
    mu, sd = standardize(y, mask)                                             # 1. y → удобный масштаб
    X, Y, M = repeat_for_stages(x, (y - mu[:, None]) / sd[:, None], mask, T)   # 2. копии на T этапов
    params = init_params((1,) + tuple(hidden) + (1,), G * T, np.random.default_rng(seed))   # 3. случайные веса
    history = gradient_descent(params, X, Y, M, iters, eta, log_every)       # 4. градиентный спуск
    best_params, E_all, best = pick_best_stage(params, X, Y, M, G, T)        # 5. лучший этап
    model = dict(hidden=tuple(hidden), params=best_params, mu=mu, sd=sd, E_all=E_all, best=best)
    if log_every:                                                            # для иллюстрации этапов
        model['history'] = np.array(history).T.reshape(G, T, -1)
        model['all_params'] = params
    return model

def predict(model, x):
    # ответ обученной сети в исходных единицах y; x: (N,) или (G, N)
    out = forward(model['params'], scale_x(np.atleast_2d(x)))[-1][:, :, 0]
    return out * model['sd'][:, None] + model['mu'][:, None]

def plot_stages(demo, d, n_stages, log_every):
    # слева — как падала ошибка на каждом этапе, справа — какие кривые получились в конце
    rms_hist = np.sqrt(2 * demo['history'][0]) * demo['sd'][0]      # ошибка → RMSE в единицах y
    its = np.arange(rms_hist.shape[1]) * log_every
    OTHER = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']   # цвета без красного
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for t in range(n_stages):
        chosen = t == demo['best'][0]
        style = dict(lw=3.5 if chosen else 1, color='red' if chosen else OTHER[t % 9], zorder=5 if chosen else 2)
        axes[0].semilogx(its + 1, rms_hist[t], label=f'этап {t + 1}' + (' (выбран)' if chosen else ''), **style)
        P_t = [[W[t:t + 1], b[t:t + 1]] for W, b in demo['all_params']]
        curve = forward(P_t, scale_x(GRID)[None])[-1][0, :, 0] * demo['sd'][0] + demo['mu'][0]
        axes[1].plot(GRID, curve, **style)
    axes[0].axhline(d['sigma'], color='gray', ls='--', lw=1)
    axes[0].set_xlabel('номер шага градиентного спуска'); axes[0].set_ylabel('RMSE на обучающей выборке')
    axes[0].set_title('Сеть 2-2, y = x sin 2πx: 10 этапов обучения'); axes[0].legend(fontsize=7, ncol=2)
    axes[1].plot(GRID, d['f'](GRID), 'g--', lw=2); axes[1].plot(d['x_tr'], d['y_tr'], 'bo', ms=4)
    axes[1].set_title('Кривые в конце каждого этапа (красная жирная — выбранная)'); axes[1].set_xlabel('x')
    plt.tight_layout(); show_figure('fig2_stages.png')

# --- иллюстрация: 10 этапов обучения сети 2-2 ---
d = DATA['x·sin 2πx']
demo = train((2, 2), d['x_tr'], d['y_tr'], T=10, log_every=25)
plot_stages(demo, d, n_stages=10, log_every=25)
DEMO_FINAL = np.sqrt(2 * demo['E_all'][0]) * demo['sd'][0]
print('RMSE на обучающей выборке в конце каждого этапа:', np.round(DEMO_FINAL, 4))
print('выбран этап', demo['best'][0] + 1, '(наименьшая ошибка)')
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. Все 12 архитектур на полной обучающей выборке

Каждая архитектура обучается на всех 30 точках (5 этапов по 5000 шагов). Для каждой считаем ошибку на обучающей выборке, на тестовой и отклонение от истинной функции. Тестовая выборка здесь только «подсматривает» ответ, чтобы потом проверить, правильно ли кросс-валидация выбрала архитектуру; сама кросс-валидация её не видит.
""")

code(r"""
def evaluate(model, d):
    # три числа для обученной сети: ошибка на обучающей, на тестовой и отклонение от истинной функции
    return dict(model=model,
                train=rmse(predict(model, d['x_tr'])[0], d['y_tr']),
                test=rmse(predict(model, d['x_te'])[0], d['y_te']),
                dev=rmse(predict(model, GRID)[0], d['f'](GRID)))

def print_full_table(name, d):
    # таблица по всем 12 сетям для одной функции; стрелка — сеть с наименьшей тестовой ошибкой
    best_test = min(ARCHS, key=lambda h: FULL[name, h]['test'])
    print(f"\n{name}: σ = {d['sigma']:.4f}   (идеальная тестовая ошибка ≈ σ)")
    print('архитектура | парам. | RMSE обуч. | RMSE тест | отклонение от истинной f')
    for hidden in ARCHS:
        r = FULL[name, hidden]
        mark = '  ← минимум теста' if hidden == best_test else ''
        print(f"{arch_name(hidden):>11s} | {param_count(hidden):6d} | {r['train']:10.4f} | {r['test']:9.4f} | {r['dev']:8.4f}{mark}")

def plot_fits(archs_to_show):
    # строки — функции, столбцы — сети; зелёная — истинная функция, красная — ответ сети
    fig, axes = plt.subplots(3, len(archs_to_show), figsize=(16, 7.5), sharex=True)
    for r, (name, d) in enumerate(DATA.items()):
        for c, hidden in enumerate(archs_to_show):
            ax = axes[r, c]; res = FULL[name, hidden]
            ax.plot(GRID, d['f'](GRID), 'g-', lw=1.5)
            ax.plot(d['x_tr'], d['y_tr'], 'bo', ms=3)
            ax.plot(GRID, predict(res['model'], GRID)[0], 'r-', lw=1.8)
            ax.set_title(f"сеть {arch_name(hidden)}: тест {res['test']:.3f}", fontsize=9)
            if c == 0: ax.set_ylabel(d['label'])
    plt.tight_layout(); show_figure('fig3_archs.png')

# обучаем все 12 сетей на всех 30 точках каждой функции
FULL = {}
for name, d in DATA.items():
    for hidden in ARCHS:
        FULL[name, hidden] = evaluate(train(hidden, d['x_tr'], d['y_tr']), d)
for name, d in DATA.items():
    print_full_table(name, d)

SHOW = [(1,), (2,), (3,), (1, 1), (2, 2), (3, 3)]     # 6 из 12 сетей для рисунка
plot_fits(SHOW)
""")

md(r"""
### 4.1. Как сеть строит функцию из «ступенек»

Сеть с одним скрытым слоем — это сумма $w_0^{(2)}+\sum_j w_j^{(2)}\tanh(w_{j1}x+w_{j0})$: каждый нейрон даёт плавную «ступеньку» (тангенс), выходной узел складывает их с весами. Ниже — вклад каждого из трёх нейронов сети `3` (пунктир) и их сумма (красная). Видно, сколько ступенек нужно каждой функции: $5x^3+x^2+5$ монотонна — хватает одной; у $\cos 2\pi x$ спуск и подъём — нужны две; у $x\sin 2\pi x$ подъём, спуск и снова подъём — три.
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, name in zip(axes, DATA):
    d = DATA[name]; m = FULL[name, (3,)]['model']
    (W1, b1), (W2, b2) = m['params']
    z = np.tanh(scale_x(GRID) @ W1[0] + b1[0])          # выходы трёх скрытых нейронов
    contrib = z * W2[0][:, 0] * m['sd'][0]              # вклад каждого нейрона в ответ (в единицах y)
    for j in range(3):
        ax.plot(GRID, contrib[:, j], '--', lw=1.3, label=f'нейрон {j + 1}')
    ax.plot(GRID, contrib.sum(1) + b2[0, 0, 0] * m['sd'][0] + m['mu'][0], 'r-', lw=2, label='сумма + смещение')
    ax.plot(GRID, d['f'](GRID), 'g:', lw=2, label='истинная')
    ax.set_title(f"{d['label']}, сеть 3"); ax.set_xlabel('x')
axes[0].legend(fontsize=7)
plt.tight_layout(); show_figure('fig4_neurons.png')
""")

# ---------------------------------------------------------------------------
md(r"""
## 5. Кросс-валидация: выбор числа слоёв и нейронов (пункт б)

`fold_masks` делит 30 точек случайно на 5 частей по 6 и для каждой части строит маску: 0 — точка в проверочной части, 1 — в обучающей. `cross_validate` обучает сеть пять раз (на каждой маске, все 5 этапов обучения внутри), считает квадраты ошибок на проверочных точках и делит сумму на 30: получается $\mathrm{RMSE}_{CV}$. В скобках — разброс RMSE по пяти отдельным частям. Выбираем архитектуру с наименьшим $\mathrm{RMSE}_{CV}$; тестовая выборка в выборе не участвует.
""")

code(r"""
def fold_masks(n, K, rng):
    # K масок: в k-й нулями отмечена k-я (проверочная) часть, единицами — обучающие точки
    folds = np.array_split(rng.permutation(n), K)
    M = np.ones((K, n))
    for k, idx in enumerate(folds):
        M[k, idx] = 0
    return M

def cross_validate(hidden, x, y, K=K_FOLDS, seed=SEED, T=T_STAGES):
    # K раундов: учим на K−1 частях, проверяем на оставшейся; возвращает RMSE_CV и RMSE каждой части
    M = fold_masks(len(x), K, np.random.default_rng(seed))
    m = train(hidden, np.tile(x, (K, 1)), np.tile(y, (K, 1)), M, T=T, seed=seed)   # K сетей сразу
    sq = ((predict(m, np.tile(x, (K, 1))) - y) ** 2) * (1 - M)   # квадраты ошибок только на проверочных точках
    fold_rmse = np.sqrt(sq.sum(1) / (1 - M).sum(1))
    return float(np.sqrt(sq.sum() / len(x))), fold_rmse

def print_cv_table(name, d):
    # таблица: оценка CV (и разброс по частям) и тестовая ошибка; стрелки — выбор CV и минимум теста
    cv = np.array([CV[name, h][0] for h in ARCHS]); te = np.array([FULL[name, h]['test'] for h in ARCHS])
    print(f"\n{name}: σ = {d['sigma']:.4f}")
    print('архитектура |  RMSE_CV  (по 5 частям)   | RMSE тест')
    for h, c, t in zip(ARCHS, cv, te):
        mark = '  ← выбор CV' if h == BEST[name] else ''
        mark += '  ← минимум теста' if h == ARCHS[int(te.argmin())] else ''
        fr = CV[name, h][1]
        print(f"{arch_name(h):>11s} | {c:8.4f}  ({fr.min():.3f} … {fr.max():.3f}) | {t:8.4f}{mark}")

def plot_cv():
    # для каждой функции: оценка CV и тестовая ошибка по 12 сетям, звезда — выбор CV
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    xs = np.arange(len(ARCHS))
    for ax, (name, d) in zip(axes, DATA.items()):
        cv = [CV[name, h][0] for h in ARCHS]; te = [FULL[name, h]['test'] for h in ARCHS]
        ax.plot(xs, cv, 'o-', label='кросс-валидация (5 частей)')
        ax.plot(xs, te, 's--', label='тестовая выборка')
        ax.axhline(d['sigma'], color='gray', ls=':', label='σ шума')
        b = ARCHS.index(BEST[name]); ax.plot(b, cv[b], 'r*', ms=16, label='выбор CV')
        ax.set_xticks(xs); ax.set_xticklabels([arch_name(h) for h in ARCHS], rotation=45)
        ax.axvline(2.5, color='k', lw=0.5)
        ax.set_title(d['label']); ax.set_xlabel('скрытые слои (нейронов в каждом)')
    axes[0].set_ylabel('RMSE'); axes[0].legend(fontsize=8)
    plt.tight_layout(); show_figure('fig5_cv.png')

# кросс-валидация для всех 12 сетей; выбираем сеть с наименьшим RMSE_CV (тест в выборе не участвует)
CV, BEST = {}, {}
for name, d in DATA.items():
    for hidden in ARCHS:
        CV[name, hidden] = cross_validate(hidden, d['x_tr'], d['y_tr'])
    BEST[name] = min(ARCHS, key=lambda h: CV[name, h][0])
    print_cv_table(name, d)
plot_cv()
""")

md(r"""
### 5.1. Выбранные сети
""")

code(r"""
def plot_best():
    # сети, выбранные кросс-валидацией, на фоне истинной функции и обучающих точек
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, (name, d) in zip(axes, DATA.items()):
        res = FULL[name, BEST[name]]
        ax.plot(GRID, d['f'](GRID), 'g-', lw=2, label='истинная функция')
        ax.plot(d['x_tr'], d['y_tr'], 'bo', ms=4, label='обучающая выборка')
        ax.plot(GRID, predict(res['model'], GRID)[0], 'r-', lw=2, label=f'сеть {arch_name(BEST[name])}')
        ax.set_title(f"{d['label']}: тест {res['test']:.3f} (σ = {d['sigma']:.3g})", fontsize=10); ax.legend(fontsize=8)
    plt.tight_layout(); show_figure('fig6_final.png')

plot_best()
for name in DATA:
    r = FULL[name, BEST[name]]
    print(f"{name:10s}: выбрана сеть {arch_name(BEST[name])}, тест {r['test']:.4f}, отклонение от f {r['dev']:.4f}")
""")

# ---------------------------------------------------------------------------
md(r"""
### 5.2. Устойчивость выбора: 5 новых выборок

Повторяем всё на пяти новых обучающих выборках по 30 точек (и пяти новых тестовых): для каждой — кросс-валидация по 12 архитектурам и обучение всех 12 сетей на полной выборке для проверки. Смотрим, какие архитектуры выбирает кросс-валидация и насколько её выбор хуже лучшей по тесту архитектуры для той же выборки.
""")

code(r"""
N_SAMPLES = 5

def new_samples(d, rng, n_samples):
    # n_samples новых пар «обучающая (30) + тестовая (500)»; возвращает 4 массива по n_samples строк
    samples = [make_sample(d['f'], N_TRAIN, d['sigma'], rng) + make_sample(d['f'], N_TEST, d['sigma'], rng)
               for _ in range(n_samples)]
    return tuple(np.array(v) for v in zip(*samples))

def cv_scores_many(hidden, xs_s, ys_s, seed):
    # кросс-валидация сразу для нескольких выборок: K частей у каждой, все сети обучаются одновременно
    n = len(xs_s)
    Ms = np.concatenate([fold_masks(N_TRAIN, K_FOLDS, np.random.default_rng(s)) for s in range(n)])
    xr = np.repeat(xs_s, K_FOLDS, 0); yr = np.repeat(ys_s, K_FOLDS, 0)
    m = train(hidden, xr, yr, Ms, seed=seed)
    sq = ((predict(m, xr) - yr) ** 2 * (1 - Ms)).reshape(n, K_FOLDS, N_TRAIN)
    return np.sqrt(sq.sum((1, 2)) / N_TRAIN)               # RMSE_CV для каждой выборки

def test_scores_many(hidden, xs_s, ys_s, xt_s, yt_s, seed):
    # обучение на полных выборках и ошибка на их тестовых выборках
    mf = train(hidden, xs_s, ys_s, seed=seed)
    return np.sqrt(np.mean((predict(mf, xt_s) - yt_s) ** 2, axis=1))

def print_stability():
    # сколько раз CV выбрала каждую сеть и её средняя тестовая ошибка; затем проигрыш выбора лучшей сети
    print('×k — сколько раз кросс-валидация выбрала архитектуру (из 5 выборок); число — средняя тестовая ошибка по 5 выборкам')
    print('архитектура | ' + ' | '.join(f'{n:^16s}' for n in DATA))
    for j, h in enumerate(ARCHS):
        row = []
        for name in DATA:
            st = STAB[name]; k = int((st['chosen'] == j).sum())
            row.append(f"{'×' + str(k) if k else '':>3s}  {st['test'][:, j].mean():8.4f}   ")
        print(f"{arch_name(h):>11s} | " + ' | '.join(row))
    print()
    for name in DATA:
        st = STAB[name]
        print(f"{name:10s}: выбор CV {[arch_name(ARCHS[c]) for c in st['chosen']]}, "
              f"тест выбранной / лучший тест: медиана {np.median(st['ratio']):.3f}, худшее {st['ratio'].max():.3f}")

def plot_stability():
    # средняя тестовая ошибка по 5 выборкам (полоса — от min до max) и сколько раз CV выбрала сеть
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    xs = np.arange(len(ARCHS))
    for ax, (name, d) in zip(axes, DATA.items()):
        st = STAB[name]
        ax.fill_between(xs, st['test'].min(0), st['test'].max(0), alpha=0.2, label='тест: от min до max по 5 выборкам')
        ax.plot(xs, st['test'].mean(0), 'o-', label='тест: среднее по 5 выборкам')
        ax.axhline(d['sigma'], color='gray', ls=':', label='σ шума')
        for j in range(len(ARCHS)):
            k = int((st['chosen'] == j).sum())
            if k:
                ax.annotate(f'CV ×{k}', (j, st['test'][:, j].mean()), textcoords='offset points', xytext=(0, 10),
                            ha='center', color='r', fontsize=9, fontweight='bold')
        ax.set_xticks(xs); ax.set_xticklabels([arch_name(h) for h in ARCHS], rotation=45)
        ax.axvline(2.5, color='k', lw=0.5); ax.set_title(d['label'])
        ax.set_xlabel('скрытые слои (нейронов в каждом)')
    axes[0].set_ylabel('RMSE на тестовой выборке'); axes[0].legend(fontsize=8)
    plt.tight_layout(); show_figure('fig7_stability.png')

STAB = {}
for i, (name, d) in enumerate(DATA.items()):
    xs_s, ys_s, xt_s, yt_s = new_samples(d, np.random.default_rng(1000 + i), N_SAMPLES)
    cvs = np.zeros((N_SAMPLES, len(ARCHS))); tes = np.zeros((N_SAMPLES, len(ARCHS)))
    for j, hidden in enumerate(ARCHS):
        cvs[:, j] = cv_scores_many(hidden, xs_s, ys_s, seed=7 + j)
        tes[:, j] = test_scores_many(hidden, xs_s, ys_s, xt_s, yt_s, seed=7 + j)
    chosen = cvs.argmin(1)                                                       # выбор CV на каждой выборке
    ratio = tes[np.arange(N_SAMPLES), chosen] / tes.min(1)                        # во сколько раз хуже лучшей
    STAB[name] = dict(cv=cvs, test=tes, chosen=chosen, ratio=ratio)
print_stability()
plot_stability()
""")

md(r"""
### 5.3. Сохранение чисел для отчёта
""")

code(r"""
tables = dict(
    sigma={n: d['sigma'] for n, d in DATA.items()},
    gradcheck=GRADCHECK,
    demo_final=[float(v) for v in DEMO_FINAL],
    archs=[arch_name(h) for h in ARCHS],
    params={arch_name(h): param_count(h) for h in ARCHS},
    full={n: {arch_name(h): {k: FULL[n, h][k] for k in ('train', 'test', 'dev')} for h in ARCHS} for n in DATA},
    cv={n: {arch_name(h): dict(cv=CV[n, h][0], fold_min=float(CV[n, h][1].min()), fold_max=float(CV[n, h][1].max()))
            for h in ARCHS} for n in DATA},
    best={n: arch_name(BEST[n]) for n in DATA},
    stab={n: dict(chosen=[arch_name(ARCHS[c]) for c in STAB[n]['chosen']],
                  mean_test={arch_name(h): float(STAB[n]['test'][:, j].mean()) for j, h in enumerate(ARCHS)},
                  ratio=[float(r) for r in STAB[n]['ratio']]) for n in DATA},
)
(HERE / 'report' / 'tables.json').write_text(json.dumps(tables, ensure_ascii=False, indent=1), encoding='utf-8')
print('Сохранено: report/tables.json и рисунки в report/figures/')
""")

# ---------------------------------------------------------------------------
md(r"""
## Выводы

1. Реализован многослойный перцептрон с одним и двумя скрытыми слоями ($\tanh$, линейный выход), обратное распространение ошибки по формулам (15)–(17) пособия, проверенное центральными разностями, и обучение градиентным спуском (11) в $T$ этапов со случайными начальными весами.
2. Для всех 12 архитектур (1–3 нейрона в каждом из одного или двух слоёв) и трёх функций получены ошибки на обучающей и тестовой выборках; по 5-частной кросс-валидации выбраны архитектуры: $y=\cos 2\pi x$ — **два скрытых слоя по 2 нейрона**, $y=5x^3+x^2+5$ — **один слой из 1 нейрона**, $y=x\sin 2\pi x$ — **один слой из 3 нейронов**. Для кубической и $x\sin$ это архитектуры с минимальной тестовой ошибкой; для $\cos$ минимум теста у одного слоя из 2 нейронов, выбранная сеть хуже на 5 %. Ошибка на тесте везде близка к уровню шума ($0{,}225$ при $\sigma=0{,}2$; $0{,}649$ при $\sigma=0{,}6$; $0{,}115$ при $\sigma=0{,}106$).
3. Нужное число нейронов определяется формой функции: столько «ступенек» $\tanh$, сколько участков монотонности. Сети с одним нейроном в первом слое строят только монотонные функции; слишком сложная сеть для простой функции переобучается.
4. На пяти новых выборках кросс-валидация выбирает разные, но всегда хорошие архитектуры (проигрыш лучшей не более 15 %); по тестовой ошибке второй скрытый слой для восстановления функции одной переменной преимуществ не дал.""")



def main():
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    here = Path(__file__).resolve().parent
    os.chdir(here)
    original_show = plt.show
    ns = {}
    cells = []
    count = 0
    started = time.perf_counter()
    outputs = []

    def captured_show():
        for num in plt.get_fignums():
            fig = plt.figure(num)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": base64.b64encode(buf.getvalue()).decode()}})
        plt.close("all")

    plt.show = captured_show
    try:
        for i, (typ, source) in enumerate(CELLS):
            cell = dict(cell_type=typ, id=f"lab4-{i:03d}", metadata={}, source=source)
            if typ == "code":
                count += 1
                outputs = []
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(compile(source, f"<cell-{count}>", "exec"), ns)
                if buf.getvalue():
                    outputs.insert(0, dict(output_type="stream", name="stdout", text=buf.getvalue()))
                cell.update(execution_count=count, outputs=outputs)
                print(f"Ячейка {count}: OK ({time.perf_counter() - started:.1f} с)", flush=True)
            cells.append(cell)
    finally:
        plt.show = original_show
        plt.close("all")
    notebook = dict(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}}, nbformat=4, nbformat_minor=5)
    path = here / "lab4_mlp.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"OK: {path}, {len(cells)} ячеек, {time.perf_counter() - started:.1f} с")


if __name__ == "__main__":
    main()

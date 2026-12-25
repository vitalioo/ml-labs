# -*- coding: utf-8 -*-
"""Собирает и выполняет самостоятельный ноутбук лабораторной 3 (NumPy + Matplotlib)."""
import base64
import contextlib
import io
import json
from pathlib import Path
import time

CELLS = []


def md(s):
    CELLS.append(("markdown", s.strip()))


def code(s):
    CELLS.append(("code", s.strip()))


md(r"""
# Лабораторная работа № 3. Элементарный перцептрон. Ансамбль элементарных перцептронов

Задания 9 и 10 со стр. 115 пособия А. В. Пролубникова «Машинное обучение. Нейронные сети» (НГУ, 2025).

**Задание 9.** Реализовать обучение элементарного перцептрона для распознавания растровых изображений.
Выбран вариант **а**: 10 элементарных перцептронов «эта цифра / другая цифра» (one-vs-rest, OvR).
Вариант б с softmax является альтернативой и здесь не используется.

**Задание 10.** Сформировать ансамбль обученных классификаторов из задания 9 и сравнить его
с отдельным классификатором и методом ближайшего соседа **на одной и той же выборке**.

**Связь с лабораторной 1.** Те же десять эталонов 8×8, полутоновые эталоны с размытием 3×3,
равномерный и неравномерный шум, те же основные параметры шума и размеры train/test 300/400.
Реализация и данные самостоятельны: запуск лабораторной 1 не требуется. Числа из её таблиц не
переносятся, поскольку здесь новые случайные выборки; kNN пересчитывается на общих с перцептроном данных.

## Теория и принятые решения

**Элементарный перцептрон (§ 5.1).** К 64 пикселям добавляем $x_0=1$ для смещения.
Для класса $c$ целевая метка $t_c=+1$, если $y=c$, и $-1$ иначе; $a_c=w_c^T\tilde x$.
При ошибке применяется правило Розенблатта:
$$w_c\leftarrow w_c+\eta t_c\tilde x.$$
В алгоритме на стр. 92 положительному классу соответствует $a_c>0$, отрицательному $a_c\le0$.
**Именно эту договорённость о нуле** используем во всех проверках и обновлениях
(в определении ступеньки на стр. 90 ноль, напротив, отнесён к +1).
Начальные веса нулевые; объекты перед каждой эпохой перемешиваются.

Теорема сходимости относится к линейно разделимым данным. Шум может нарушать разделимость,
поэтому ограничиваем обучение 60 эпохами и для **каждого бинарного перцептрона** сохраняем веса
с наименьшим числом ошибок на его обучающей выборке (*pocket*, проверка в конце эпохи).
При равенстве сохраняется более ранний вариант. Валидационные и тестовые метки для этого не используются.
Нулевая ошибка на train сама по себе не доказывает хорошую точность на test.

**Из десяти бинарных ответов в одну цифру.** Несколько перцептронов могут ответить «да» или все «нет».
Берём $\arg\max_c d_c(x)$, где $d_c=a_c/\|w_{c,1:64}\|_2$ - подписанное расстояние до гиперплоскости.
Смещение не входит в норму. Это явно заданное правило разрешает оба случая; при точной ничьей выбирается
меньшая цифра. Нормировка делает оценки разных бинарных моделей сопоставимыми.

**Ансамбль.** Обучаем $B=15$ самостоятельных OvR-классификаторов (всего 150 бинарных перцептронов)
на стратифицированных bootstrap-выборках: по 30 объектов с возвращением из каждого класса train.
Дополнительное разнообразие даёт разный порядок обучения. Ответ - большинство голосов классификаторов;
при ничьей выбираем среди лидеров класс с максимальным средним $d_c$, затем меньшую цифру.
Один OvR-классификатор - базовая многоклассовая модель; ансамбль состоит из нескольких таких моделей.

**Протокол.** В каждом из четырёх режимов независимо генерируются train 300, validation 200 и test 400.
Пиксели серых изображений делятся на 255, бинарные остаются в [0,1]; статистики test не используются.
$\eta=1$, 60 эпох и 15 участников фиксируются заранее. Для kNN по validation выбираются мера
(евклидова или манхэттенская) и $k\in\{1,3,5,7,9,11,15\}$; отдельно приводится 1NN.
Все итоговые модели обучены только на train и проверены на одном test данного режима.
Повторяем весь протокол для пяти seed. Это исследование шума вокруг десяти заданных эталонов,
а не оценка распознавания произвольного почерка, сдвигов или поворотов.
""")

code(r"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

SEED = 42
N = 8
N_TRAIN, N_VAL, N_TEST = 30, 20, 40  # на каждый класс
EPOCHS, ETA, B_ENSEMBLE = 60, 1.0, 15
K_VALUES = [1, 3, 5, 7, 9, 11, 15]
REPEAT_SEEDS = [42, 43, 44, 45, 46]
# Поддерживаются запуск из папки лабораторной и из корня проекта.
HERE = Path.cwd() if Path.cwd().name == 'lab3_perceptron' else Path.cwd() / 'lab3_perceptron'
FIG_DIR = HERE / 'report' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'figure.dpi': 100})

def show_figure(name):
    plt.savefig(FIG_DIR / name, dpi=150, bbox_inches='tight')
    plt.show()

def accuracy(y, pred):
    return float(100 * np.mean(y == pred))
""")

md("## 1. Эталоны и зашумление\n\nГенерация повторяет лабораторную 1, но генератор случайных чисел передаётся явно. Для неравномерного шума вероятность линейно растёт от 0 до 2p; при используемых p > 0,5 она обрезается в 1, поэтому фактическая средняя вероятность может быть меньше p. Ниже она вычисляется явно, а преимущество такого режима не приписывается только расположению шума.")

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
bin_t = np.array([[[float(ch == '#') for ch in row] for row in DIGIT_ART[d]] for d in range(10)])

def blur3(img):
    pad = np.pad(img, 1)
    out = np.zeros_like(img)
    for i in range(N):
        for j in range(N):
            out[i, j] = 0.6 * img[i, j] + 0.4 * pad[i:i+3, j:j+3].mean()
    return np.round(out)

gray_t = np.array([blur3(255.0 * img) for img in bin_t])

def noise_prob_map(p, uniform):
    if uniform:
        return np.full((N, N), p)
    ii, jj = np.indices((N, N))
    return np.clip(p * (ii + jj) / (N - 1), 0, 1)

def make_dataset(templates, n_per_class, p, delta, uniform, binary, rng):
    y = np.repeat(np.arange(10), n_per_class)
    images = templates[y].copy()
    mask = rng.random(images.shape) < noise_prob_map(p, uniform)
    if binary:
        images[mask] = 1 - images[mask]
    else:
        eps = rng.uniform(-delta, delta, images.shape)
        images = np.clip(np.round(images + mask * eps), 0, 255) / 255.0
    return images.reshape(-1, N*N), y

CASES = [
    dict(name='бинарные, равномерный', templates=bin_t, binary=True, uniform=True, p=0.20, delta=1.0),
    dict(name='бинарные, неравномерный', templates=bin_t, binary=True, uniform=False, p=0.20, delta=1.0),
    dict(name='полутоновые, равномерный', templates=gray_t, binary=False, uniform=True, p=0.80, delta=220.0),
    dict(name='полутоновые, неравномерный', templates=gray_t, binary=False, uniform=False, p=0.80, delta=220.0),
]

def sample_case(case, count, seed, p=None):
    return make_dataset(case['templates'], count, case['p'] if p is None else p,
                        case['delta'], case['uniform'], case['binary'], np.random.default_rng(seed))

def make_splits(case, case_id, seed):
    # Независимые потоки не зависят от числа ранее нарисованных изображений.
    streams = np.random.SeedSequence([seed, case_id, 100]).spawn(3)
    return tuple(sample_case(case, count, stream) for count, stream in
                 zip([N_TRAIN, N_VAL, N_TEST], streams))

fig, axes = plt.subplots(5, 10, figsize=(11.5, 6))
for c in range(10):
    axes[0, c].imshow(bin_t[c], cmap='gray_r', vmin=0, vmax=1)
    axes[0, c].set_title(str(c))
for r, case in enumerate(CASES, 1):
    X, _ = sample_case(case, 1, 700 + r)
    for c in range(10):
        axes[r, c].imshow(X[c].reshape(N,N), cmap='gray_r', vmin=0, vmax=1)
    axes[r, 0].set_ylabel(case['name'].replace(', ', '\n'), fontsize=8)
for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([])
axes[0, 0].set_ylabel('эталоны')
plt.tight_layout()
show_figure('fig1.png')
for case in CASES:
    print(f"{case['name']:30s}: p = {case['p']:.2f}, средняя вероятность маски = "
          f"{noise_prob_map(case['p'], case['uniform']).mean():.4f}")
""")

md(r"""
## 2. Задание 9. Обучение десяти элементарных перцептронов

Строка матрицы $W$ - веса одного бинарного перцептрона. Для одного объекта вычисляем десять
независимых бинарных ошибок и обновляем только ошибившиеся строки. Это векторизация десяти
отдельных алгоритмов Розенблатта, а не градиентный спуск для softmax. В историю записываем число
обновлений за эпоху, бинарные ошибки текущих и сохранённых весов и точность OvR на train.
""")

code(r"""
def with_bias(X):
    return np.column_stack([np.ones(len(X)), X])

def decision_scores(W, X):
    norm = np.linalg.norm(W[:, 1:], axis=1)
    return (with_bias(X) @ W.T) / np.maximum(norm, 1e-12)

def ovr_predict(W, X):
    return decision_scores(W, X).argmax(axis=1)

def fit_ovr(X, y, epochs=EPOCHS, eta=ETA, seed=SEED):
    if eta <= 0 or epochs < 1:
        raise ValueError('Нужны eta > 0 и epochs >= 1')
    Xb = with_bias(X)
    targets = np.where(y[:, None] == np.arange(10), 1, -1)
    W = np.zeros((10, Xb.shape[1]))
    pocket = W.copy()
    best_errors = (np.where(Xb @ W.T > 0, 1, -1) != targets).sum(axis=0)
    history = []
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        updates = 0
        for i in rng.permutation(len(X)):
            pred = np.where(W @ Xb[i] > 0, 1, -1)
            wrong = pred != targets[i]
            W[wrong] += eta * targets[i, wrong, None] * Xb[i]
            updates += int(wrong.sum())
        errors = (np.where(Xb @ W.T > 0, 1, -1) != targets).sum(axis=0)
        improved = errors < best_errors
        pocket[improved] = W[improved]
        best_errors[improved] = errors[improved]
        history.append(dict(epoch=epoch+1, updates=updates, binary_errors=int(errors.sum()),
                            pocket_errors=int(best_errors.sum()),
                            train_accuracy=accuracy(y, ovr_predict(pocket, X))))
        if not errors.any():
            break
    return pocket, history

# Проверки смысла алгоритма: чистые эталоны разделимы, XOR - нет.
W_clean, h_clean = fit_ovr(bin_t.reshape(10, -1), np.arange(10), epochs=200)
assert np.array_equal(ovr_predict(W_clean, bin_t.reshape(10, -1)), np.arange(10))
assert h_clean[-1]['binary_errors'] == 0
W_eta, h_eta = fit_ovr(bin_t.reshape(10, -1), np.arange(10), epochs=200, eta=0.1)
assert np.array_equal(ovr_predict(W_clean, bin_t.reshape(10, -1)),
                      ovr_predict(W_eta, bin_t.reshape(10, -1)))
xor_X = np.array([[0.,0.], [0.,1.], [1.,0.], [1.,1.]])
xor_y = np.array([0,1,1,0])
W_xor, h_xor = fit_ovr(xor_X, xor_y, epochs=40)
assert h_xor[-1]['binary_errors'] > 0
assert len(h_xor) == 40
# При a=0 отрицательная метка не обновляет веса, положительная обновляет.
W_one, _ = fit_ovr(np.array([[0.]]), np.array([3]), epochs=1)
assert W_one[3, 0] == 1 and np.count_nonzero(W_one) == 1
print(f"Чистые эталоны: train = 100 %, бинарных ошибок 0, эпох {len(h_clean)}.")
print(f"XOR: после {len(h_xor)} эпох бинарных ошибок {h_xor[-1]['binary_errors']} (сходимости нет).")
print('Граница a=0 и изменение коэффициента обучения: проверки пройдены.')
print('При нулевых начальных весах постоянная eta лишь масштабирует веса; уменьшение eta')
print('само по себе не обязано увеличивать число обновлений. В эксперименте eta фиксирована.')
""")

md(r"""
## 3. Метод ближайшего соседа и ансамбль

Для kNN упорядочивание по квадрату евклидова расстояния совпадает с упорядочиванием по евклидову.
Используем квадрат без извлечения корня. При равенстве числа голосов выбирается класс ближайшего
из соседей, участвующих в ничьей (как в лабе 1); расстояния сортируются стабильно.
Бэггинг использует только исходный train. Синтетические новые картинки для участников не добавляются.
""")

code(r"""
def distance_matrix(A, B, metric):
    if metric == 'евклидова':
        return np.maximum((A*A).sum(1)[:, None] + (B*B).sum(1)[None, :] - 2*A@B.T, 0)
    if metric == 'манхэттенская':
        return np.abs(A[:, None, :] - B[None, :, :]).sum(axis=2)
    raise ValueError(metric)

def predict_from_neighbors(neighbor_labels, k):
    pred = []
    for labels in neighbor_labels[:, :k]:
        counts = np.bincount(labels, minlength=10)
        leaders = np.flatnonzero(counts == counts.max())
        pred.append(next(int(c) for c in labels if c in leaders))
    return np.array(pred)

def knn_predict(X_train, y_train, X, k=1, metric='евклидова'):
    order = np.argsort(distance_matrix(X, X_train, metric), axis=1, kind='stable')
    return predict_from_neighbors(y_train[order], k)

def select_knn(X_train, y_train, X_val, y_val):
    rows = []
    for metric in ['евклидова', 'манхэттенская']:
        order = np.argsort(distance_matrix(X_val, X_train, metric), axis=1, kind='stable')
        for k in K_VALUES:
            rows.append(dict(metric=metric, k=k,
                             val_accuracy=accuracy(y_val, predict_from_neighbors(y_train[order], k))))
    # Первая пара при равенстве: сначала евклидова мера, затем меньшее k.
    return max(rows, key=lambda row: row['val_accuracy']), rows

def stratified_bootstrap(y, rng):
    return np.concatenate([rng.choice(np.flatnonzero(y == c), np.sum(y == c), replace=True)
                           for c in range(10)])

def fit_ensemble(X, y, seed, B=B_ENSEMBLE):
    rng = np.random.default_rng(seed)
    models = []
    for _ in range(B):
        idx = stratified_bootstrap(y, rng)
        W, _ = fit_ovr(X[idx], y[idx], seed=int(rng.integers(0, 2**31)))
        models.append(W)
    return models

def ensemble_predict(models, X):
    scores = np.array([decision_scores(W, X) for W in models])
    votes = np.eye(10, dtype=int)[scores.argmax(axis=2)].sum(axis=0)
    tied = votes == votes.max(axis=1, keepdims=True)
    return np.where(tied, scores.mean(axis=0), -np.inf).argmax(axis=1)

# Проверяем kNN на простой геометрии, bootstrap и правило голосования.
assert np.array_equal(knn_predict(np.array([[0.], [2.], [5.]]), np.array([0,1,2]),
                                 np.array([[0.1], [4.9]])), [0,2])
assert predict_from_neighbors(np.array([[3,2,2,3]]), 4)[0] == 3
idx = stratified_bootstrap(np.repeat(np.arange(10), N_TRAIN), np.random.default_rng(1))
assert np.array_equal(np.bincount(np.repeat(np.arange(10), N_TRAIN)[idx]), np.full(10, N_TRAIN))
assert np.array_equal(ensemble_predict([W_clean], bin_t.reshape(10,-1)), np.arange(10))
print('Проверки kNN, ничьей голосов, состава bootstrap и ансамбля из одного участника пройдены.')
""")

md("## 4. Основной эксперимент\n\nЧетыре режима, seed = 42. Для каждого режима наборы train/validation/test генерируются один раз и передаются всем методам. В таблице точность дана в процентах; 1NN использует евклидову меру. Гиперпараметры kNN выбираются только по validation.")

code(r"""
def run_case(case, case_id, seed):
    (Xtr, ytr), (Xv, yv), (Xte, yte) = make_splits(case, case_id, seed)
    # Обучение и выбор параметров завершаются до оценки на test.
    W, history = fit_ovr(Xtr, ytr, seed=seed)
    models = fit_ensemble(Xtr, ytr, seed=np.random.SeedSequence([seed, case_id, 200]))
    best, grid = select_knn(Xtr, ytr, Xv, yv)
    predictions = {
        '1NN': knn_predict(Xtr, ytr, Xte),
        'kNN': knn_predict(Xtr, ytr, Xte, best['k'], best['metric']),
        'OvR': ovr_predict(W, Xte),
        'Ансамбль': ensemble_predict(models, Xte),
    }
    assert all(pred.shape == yte.shape for pred in predictions.values())
    return dict(case=case, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, W=W, models=models,
                history=history, best=best, grid=grid, predictions=predictions,
                train_accuracy=accuracy(ytr, ovr_predict(W, Xtr)),
                accuracy={name: accuracy(yte, pred) for name, pred in predictions.items()})

RESULTS = {}
for case_id, case in enumerate(CASES):
    result = run_case(case, case_id, SEED)
    RESULTS[case['name']] = result
    print(case['name'])
    print(f"  kNN: k={result['best']['k']}, мера {result['best']['metric']}, "
          f"validation {result['best']['val_accuracy']:.2f}%")
    print('  Test: ' + '; '.join(f'{name} {acc:.2f}%' for name, acc in result['accuracy'].items()))
    print(f"  OvR train {result['train_accuracy']:.2f}%, эпох {len(result['history'])}, "
          f"сумма бинарных pocket-ошибок {result['history'][-1]['pocket_errors']}")

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, (name, result) in zip(axes.flat, RESULTS.items()):
    h = result['history']
    ax.plot([r['epoch'] for r in h], [r['binary_errors'] for r in h], alpha=.7, label='текущие веса')
    ax.plot([r['epoch'] for r in h], [r['pocket_errors'] for r in h], lw=2, label='pocket')
    ax.set_title(name); ax.set_xlabel('эпоха'); ax.set_ylabel('бинарные ошибки на train')
    ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); show_figure('fig2.png')

fig, ax = plt.subplots(figsize=(11, 4.6))
x = np.arange(4); names = ['1NN', 'kNN', 'OvR', 'Ансамбль']
for i, method in enumerate(names):
    values = [r['accuracy'][method] for r in RESULTS.values()]
    bars = ax.bar(x + (i-1.5)*.19, values, .19, label=method)
    ax.bar_label(bars, fmt='%.1f', fontsize=8, padding=2)
ax.set_xticks(x, [c['name'].replace(', ', '\n') for c in CASES], fontsize=9)
ax.set_ylim(0, 108); ax.set_ylabel('точность на test, %'); ax.legend(ncol=4, loc='upper center')
ax.grid(axis='y', alpha=.25); plt.tight_layout(); show_figure('fig3.png')
""")

md(r"""
### Разбор результатов ячейки 5

В этой ячейке показан основной опыт с seed = 42. В каждом из четырёх режимов все методы проверяются на одних и тех же 400 тестовых картинках. Это результаты одного опыта; средние по пяти повторениям будут дальше, в ячейке 7.

**Что означают названия режимов.** Бинарные картинки состоят из нулей и единиц, полутоновые содержат промежуточные яркости. При равномерном шуме вероятность испортить пиксель одинакова по всей картинке, при неравномерном она зависит от места: в нашем генераторе растёт к правому нижнему углу.

**Как читать строку `kNN: k=15, мера евклидова, validation 89.50%`.** Для kNN попробовали несколько значений k и две меры расстояния. На отдельной валидационной выборке из 200 картинок лучшим оказался вариант с 15 соседями и евклидовой мерой: он правильно распознал 89,50 % картинок. Это выбор настроек; итоговая проверка проводится на другой выборке — test. В остальных режимах выбраны свои настройки: k = 5 с евклидовой мерой, k = 9 с евклидовой и k = 15 с манхэттенской.

**Как читать строку `Test`.** Здесь сравниваются четыре отдельных метода: `1NN` берёт ответ одной ближайшей картинки; `kNN` использует несколько соседей с выбранными по validation настройками; `OvR` — один классификатор из десяти перцептронов; `Ансамбль` объединяет ответы 15 таких классификаторов. kNN в ансамбль не входит. Например, 93 % на test означает 372 правильных ответа из 400 и 28 ошибок. Validation и test содержат разные картинки, поэтому их проценты могут отличаться в любую сторону.

**Как читать строку `OvR train 100.00%, эпох 18, сумма бинарных pocket-ошибок 0`.** Сохранённый OvR правильно определил цифры всех 300 обучающих картинок. Потребовалось 18 полных проходов по train; обучение завершилось раньше лимита 60, потому что у текущих десяти перцептронов не осталось бинарных ошибок. Ноль pocket-ошибок означает, что сохранённые перцептроны тоже без ошибок отвечают «моя цифра / другая» на train. Это не означает нулевую ошибку на новых картинках: здесь test у OvR равен 91,50 %.

**Первый рисунок показывает, как программа училась.** На нём четыре графика — по одному для каждого режима картинок и шума. По горизонтали указано число проходов по обучающим картинкам, по вертикали — сколько неверных ответов «моя цифра / другая» суммарно дали десять перцептронов. Чем ниже линия, тем меньше ошибок; это количество ошибок, а не проценты.

Линия «текущие веса» показывает результат модели на данном шаге обучения, а «pocket» — лучший сохранённый результат. В начале ошибок много, затем линии в целом опускаются и в конце доходят до нуля: модель научилась без ошибок отвечать на обучающие примеры. Неровности линии означают, что улучшение шло не на каждом проходе. На правых графиках, с неравномерным шумом, ноль достигнут быстрее: за 8 и 9 проходов вместо 18 и 13 на левых. Здесь видно ход обучения отдельного OvR; сравнения с kNN и ансамблем на этом рисунке нет. Ноль относится только к обучающим картинкам — качество на новых показывает второй рисунок.

**Второй рисунок — точность на новых картинках.** По горизонтали — четыре режима, по вертикали — процент правильно распознанных цифр на test. В каждой группе четыре столбика для 1NN, kNN, OvR и ансамбля; чем выше столбик, тем лучше результат. Подписи над столбиками округлены до одного знака, а точные значения приведены в текстовом выводе и таблице ниже. В отличие от первого рисунка, здесь оценивается окончательная цифра, а не десять отдельных бинарных ответов.

| Режим | 1NN | kNN | OvR | Ансамбль | Кто лучше в этом опыте |
|---|---:|---:|---:|---:|---|
| Бинарные, равномерный шум | 84,25 % | 93,00 % | 91,50 % | 93,00 % | kNN и ансамбль поровну |
| Бинарные, неравномерный шум | 89,25 % | 95,25 % | 96,50 % | 97,00 % | Ансамбль |
| Полутоновые, равномерный шум | 84,25 % | 92,25 % | 88,75 % | 92,50 % | Ансамбль |
| Полутоновые, неравномерный шум | 92,50 % | 99,25 % | 95,50 % | 98,75 % | kNN |

**Что видно из сравнения.** Ансамбль улучшил отдельный OvR во всех четырёх режимах: на 1,50; 0,50; 3,75 и 3,25 процентного пункта соответственно. Например, 93,00 − 91,50 = 1,50 п.п. Но ансамбль не всегда лучший среди всех методов: в последнем режиме kNN точнее на 0,50 п.п., то есть на две картинки из 400. kNN во всех режимах лучше 1NN; использование нескольких соседей в этих опытах помогло уменьшить влияние отдельной похожей шумной картинки.

В этих опытах неравномерный шум распознаётся лучше равномерного. Возможное объяснение — часть изображения остаётся слабее испорченной; при этом для серого неравномерного режима из-за ограничения вероятности единицей средняя вероятность изменения пикселя равна примерно 0,7281 вместо 0,8. Поэтому разницу нельзя объяснять только расположением шума. Наконец, 100 % на train при меньшей точности на test показывает, что распознавание обучающих примеров не гарантирует такие же ответы на новых.

**Что сказать на защите.** «На первом рисунке видно, как при обучении уменьшаются бинарные ошибки отдельного классификатора; pocket сохраняет лучшие найденные веса. На втором сравнивается точность четырёх методов на новых общих тестовых изображениях: ансамбль улучшил отдельный OvR во всех режимах, но в одном режиме лучший результат показал kNN. Все основные OvR достигли 100 % на train, однако на test ошибки сохранились».
""")

md(r"""
### 4.1. Бинарные ответы и ошибки по цифрам

Для каждого перцептрона приводим полноту положительного класса (TPR) и специфичность (TNR).
Обычная бинарная accuracy могла бы вводить в заблуждение: ответ «всегда другая цифра» уже даёт 90 %.
Матрицы ошибок многоклассовых моделей имеют строки «истина», столбцы «предсказание»; сумма каждой
строки равна 40. Весовые изображения показывают, какие пиксели увеличивают или уменьшают оценку цифры.
""")

code(r"""
def confusion(y, pred):
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    return matrix

for name, result in RESULTS.items():
    raw = with_bias(result['Xte']) @ result['W'].T
    positive = raw > 0
    active = positive.sum(axis=1)
    print(f'\n{name}: нет положительных ответов {np.sum(active == 0)}/{len(active)}, '
          f'несколько ответов {np.sum(active > 1)}/{len(active)}')
    print('цифра    TPR,%    TNR,%')
    for c in range(10):
        is_c = result['yte'] == c
        print(f'{c:5d} {100*positive[is_c,c].mean():8.2f} {100*(~positive[~is_c,c]).mean():8.2f}')

fig, axes = plt.subplots(4, 3, figsize=(10.5, 12))
for row, (name, result) in enumerate(RESULTS.items()):
    for col, method in enumerate(['kNN', 'OvR', 'Ансамбль']):
        ax = axes[row, col]
        matrix = confusion(result['yte'], result['predictions'][method])
        assert np.array_equal(matrix.sum(1), np.full(10, N_TEST))
        ax.imshow(matrix, cmap='Blues', vmin=0, vmax=N_TEST)
        for i in range(10):
            for j in range(10):
                if matrix[i,j]:
                    ax.text(j, i, str(matrix[i,j]), ha='center', va='center', fontsize=6,
                            color='white' if matrix[i,j] > N_TEST/2 else 'black')
        ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.tick_params(labelsize=7)
        ax.set_title(f"{method}: {result['accuracy'][method]:.1f}%", fontsize=10)
        ax.set_xlabel('предсказание', fontsize=8)
        ax.set_ylabel(name.replace(', ', '\n') + '\nистина' if col == 0 else 'истина', fontsize=8)
plt.tight_layout(); show_figure('fig4.png')

result = RESULTS[CASES[0]['name']]
weights = result['W'][:, 1:].reshape(10,N,N)
limit = np.abs(weights).max()
fig, axes = plt.subplots(2,5,figsize=(10,4))
for c, ax in enumerate(axes.flat):
    ax.imshow(weights[c], cmap='RdBu_r', vmin=-limit, vmax=limit)
    ax.set_title(f'цифра {c}, b={result["W"][c,0]:.0f}', fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
plt.suptitle('Веса OvR: красный повышает оценку, синий понижает')
plt.tight_layout(); show_figure('fig5.png')
""")

md("## 5. Задание 10. Размер ансамбля и устойчивость результата\n\nСначала сравниваем заранее фиксированные размеры ансамбля B = 1, 3, 5, 9, 15, используя префиксы одного набора участников. B = 1 здесь - bootstrap-участник, а отдельный OvR обучен на полном train. Эти тестовые кривые служат описанием и не используются для подбора B. Затем повторяем весь протокол при пяти seed, заново создавая данные, обучая модели и выбирая kNN по validation. Среднее ± выборочное стандартное отклонение показывает разброс между пятью опытами, а не доверительный интервал.")

code(r"""
B_VALUES = [1, 3, 5, 9, 15]
SIZE_CURVES = {}
fig, ax = plt.subplots(figsize=(9,4.5))
for name, result in RESULTS.items():
    values = [accuracy(result['yte'], ensemble_predict(result['models'][:b], result['Xte'])) for b in B_VALUES]
    SIZE_CURVES[name] = values
    ax.plot(B_VALUES, values, marker='o', label=name)
    print(f'{name:30s}: ' + ', '.join(f'B={b}: {a:.2f}%' for b,a in zip(B_VALUES, values)))
ax.set_xticks(B_VALUES); ax.set_xlabel('число OvR-классификаторов'); ax.set_ylabel('точность на test, %')
ax.grid(alpha=.3); ax.legend(fontsize=9); plt.tight_layout(); show_figure('fig6.png')

REPEATS = {name: [] for name in RESULTS}
for case_id, case in enumerate(CASES):
    for seed in REPEAT_SEEDS:
        result = RESULTS[case['name']] if seed == SEED else run_case(case, case_id, seed)
        REPEATS[case['name']].append(dict(seed=seed, accuracy=result['accuracy'], best=result['best']))
    rows = REPEATS[case['name']]
    print('\n' + case['name'])
    for method in names:
        values = np.array([row['accuracy'][method] for row in rows])
        print(f'  {method:10s}: {values.mean():.2f} ± {values.std(ddof=1):.2f}%')
    diff = np.array([r['accuracy']['Ансамбль'] - r['accuracy']['OvR'] for r in rows])
    print(f'  Ансамбль − OvR по парным опытам: {diff.mean():+.2f} ± {diff.std(ddof=1):.2f} п.п.; '
          f'победы/ничьи/поражения {np.sum(diff>0)}/{np.sum(diff==0)}/{np.sum(diff<0)}')
""")

md("### 5.1. Устойчивость к изменению уровня шума\n\nМодели из основного опыта не переобучаются. Для каждого уровня p генерируем отдельный общий тест из 1000 изображений (100 на цифру), сохраняя тип шума и амплитуду. Выбранные по validation мера и k фиксированы. Для бинарных изображений меняется вероятность инверсии, для серых - вероятность добавления шума амплитуды 220. При p = 0 проверяются многократные копии чистых эталонов. Это проверка смены распределения относительно фиксированного обучения.")

code(r"""
NOISE_CURVES = {}
fig, axes = plt.subplots(2,2,figsize=(11,7))
for case_id, (ax, case) in enumerate(zip(axes.flat, CASES)):
    result = RESULTS[case['name']]
    p_values = [0., .1, .2, .3, .4] if case['binary'] else [0., .2, .4, .6, .8, 1.]
    curves = {method: [] for method in names}
    for level_id, p in enumerate(p_values):
        X, y = sample_case(case, 100, np.random.SeedSequence([900,case_id,level_id]), p=p)
        pred = {'1NN': knn_predict(result['Xtr'], result['ytr'], X),
                'kNN': knn_predict(result['Xtr'], result['ytr'], X, result['best']['k'], result['best']['metric']),
                'OvR': ovr_predict(result['W'], X), 'Ансамбль': ensemble_predict(result['models'], X)}
        for method in names:
            curves[method].append(accuracy(y, pred[method]))
    NOISE_CURVES[case['name']] = dict(p=p_values, accuracy=curves)
    for method in names:
        ax.plot(p_values, curves[method], marker='o', label=method)
    ax.axvline(case['p'], color='gray', ls='--', label='p обучения')
    ax.set_title(case['name']); ax.set_xlabel('параметр p тестового шума'); ax.set_ylabel('точность, %')
    ax.set_ylim(0,105); ax.grid(alpha=.3); ax.legend(fontsize=8)
plt.tight_layout(); show_figure('fig7.png')
""")

md("### 5.2. Примеры исправленных и оставшихся ошибок\n\nПоказываем изображения, на которых ансамбль исправил ошибку отдельного OvR, и изображения, где ошибся сам ансамбль. Отбор нужен только для иллюстрации уже измеренных результатов. Он не участвует в обучении.")

code(r"""
fig, axes = plt.subplots(2,6,figsize=(11,4.2))
examples = [[], []]
for name, result in RESULTS.items():
    y = result['yte']; single = result['predictions']['OvR']; ens = result['predictions']['Ансамбль']
    for row, mask in enumerate([(single != y) & (ens == y), ens != y]):
        for i in np.flatnonzero(mask):
            if len(examples[row]) < 6:
                examples[row].append((result, i))
for row in range(2):
    for col, ax in enumerate(axes[row]):
        ax.axis('off')
        if col < len(examples[row]):
            result, i = examples[row][col]
            ax.imshow(result['Xte'][i].reshape(N,N), cmap='gray_r', vmin=0,vmax=1)
            ax.set_title(f"истина {result['yte'][i]}\nOvR {result['predictions']['OvR'][i]}, ансамбль {result['predictions']['Ансамбль'][i]}", fontsize=9)
axes[0,0].text(-.25,.5,'исправлены',rotation=90,va='center',transform=axes[0,0].transAxes)
axes[1,0].text(-.25,.5,'ошибки ансамбля',rotation=90,va='center',transform=axes[1,0].transAxes)
plt.tight_layout(); show_figure('fig8.png')
""")

md("## 6. Численные выводы и экспорт результатов\n\nВыводы ниже вычисляются из фактических предсказаний. В них нет предположения, что ансамбль обязан победить kNN или отдельную модель.")

code(r"""
SUMMARY = []
for name, result in RESULTS.items():
    rows = REPEATS[name]
    stats = {}
    for method in names:
        values = np.array([r['accuracy'][method] for r in rows])
        stats[method] = dict(mean=float(values.mean()), std=float(values.std(ddof=1)))
    diff = np.array([r['accuracy']['Ансамбль'] - r['accuracy']['OvR'] for r in rows])
    item = dict(case=name, main=result['accuracy'], train_accuracy=result['train_accuracy'], best=result['best'],
                stats=stats, gain_mean=float(diff.mean()), gain_std=float(diff.std(ddof=1)),
                wins=int(np.sum(diff>0)), ties=int(np.sum(diff==0)), losses=int(np.sum(diff<0)),
                epochs=len(result['history']), pocket_errors=result['history'][-1]['pocket_errors'],
                confusion={method: confusion(result['yte'], result['predictions'][method]).tolist() for method in names})
    SUMMARY.append(item)
    best_method = max(stats, key=lambda m: stats[m]['mean'])
    print(f"{name}: на пяти выборках лучшее среднее у {best_method} ({stats[best_method]['mean']:.2f}%). "
          f"Ансамбль − OvR: {diff.mean():+.2f} п.п.; побед {item['wins']}, ничьих {item['ties']}, поражений {item['losses']}.")

TABLES = dict(seed=SEED, repeat_seeds=REPEAT_SEEDS, epochs=EPOCHS, ensemble_size=B_ENSEMBLE,
              sizes=dict(train=N_TRAIN*10, validation=N_VAL*10, test=N_TEST*10), summary=SUMMARY,
              repeats=REPEATS, size_curves=SIZE_CURVES, B_values=B_VALUES, noise_curves=NOISE_CURVES,
              validation_grids={name: r['grid'] for name,r in RESULTS.items()})
with (HERE / 'report' / 'tables.json').open('w', encoding='utf-8') as f:
    json.dump(TABLES, f, ensure_ascii=False, indent=2)
print('\nРезультаты сохранены в report/tables.json; рисунки в report/figures/.')
""")

md(r"""
## Выводы

1. Реализован вариант 9а: десять элементарных перцептронов с правилом Розенблатта и смещением,
   объединённых в многоклассовый OvR-классификатор. На чистых эталонах достигнуто ноль бинарных ошибок;
   на XOR проверено ограничение линейной разделимости. Для шумных данных использованы лимит эпох и pocket.
2. Для задания 10 реализован бэггинг из 15 OvR-классификаторов. Bootstrap и перемешивание делают
   участников разными; голосование уменьшает влияние отдельных неустойчивых решений. Все участники
   используют один исходный train, не увеличивая объём доступных размеченных данных.
3. Сравнение с отдельным OvR, 1NN и kNN выполнено на одних и тех же test-объектах в четырёх режимах.
   Параметры kNN выбраны по отдельной validation, тест не используется для настройки. Конкретные проценты
   и парные выигрыши приведены в предыдущей ячейке и в отчёте; улучшение при увеличении B не обязано
   быть монотонным, а превосходство над kNN не гарантируется.
4. Пять независимых опытов характеризуют устойчивость результата; для сравнения методов используются
   парные разности точностей. Пять seed недостаточно для сильного утверждения о статистической значимости.
   Стандартное отклонение здесь описывает наблюдаемый разброс.
5. При фиксированном размере входа OvR хранит 650 весов, ансамбль - 9750; kNN хранит 300×64 признаков
   и 300 меток. Предсказание OvR требует $O(10d)$ операций, ансамбля $O(B\cdot10d)$, kNN - минимум
   $O(N_{train}d)$ для расстояний (в этой реализации также сортируются соседи). У ансамбля выше затраты
   на обучение и предсказание по сравнению с отдельным OvR.
6. Результаты относятся к зашумлённым копиям фиксированных эталонов. Проверка произвольного почерка
   требует иной выборки. Полутоновый неравномерный шум после обрезки вероятностей имеет среднюю
   вероятность изменения меньше 0,8; это ограничивает прямую интерпретацию сравнения типов шума.

**Воспроизведение.** Выполнить все ячейки сверху вниз; нужны только NumPy и Matplotlib.
`build_notebook.py` выполняет тот же код и сохраняет ноутбук с текстовыми выводами и встроенными PNG.
Отчёт строится отдельно из `report/tables.json` и этих же рисунков, поэтому числа не переписываются вручную.
""")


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

    def captured_show():
        for num in plt.get_fignums():
            fig = plt.figure(num)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": base64.b64encode(buf.getvalue()).decode()}})
        plt.close("all")

    plt.show = captured_show
    try:
        for i, (typ, source) in enumerate(CELLS):
            cell = dict(cell_type=typ, id=f"lab3-{i:03d}", metadata={}, source=source)
            if typ == "code":
                count += 1
                outputs = []
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    exec(compile(source, f"<cell-{count}>", "exec"), ns)
                if buf.getvalue():
                    outputs.insert(0, dict(output_type="stream", name="stdout", text=buf.getvalue()))
                cell.update(execution_count=count, outputs=outputs)
                print(f"Ячейка {count}: OK ({time.perf_counter()-started:.1f} с)", flush=True)
            cells.append(cell)
    finally:
        plt.show = original_show
        plt.close("all")
    notebook = dict(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}}, nbformat=4, nbformat_minor=5)
    path = here / "lab3_perceptron.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"OK: {path}, {len(cells)} ячеек, {time.perf_counter()-started:.1f} с")


if __name__ == "__main__":
    main()

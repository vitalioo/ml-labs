"""Выполняет ячейки и сохраняет ноутбук с результатами, как в лабораторной 4."""
import base64
import contextlib
import io
import json
import os
import platform
import time
from pathlib import Path

CELLS = []


def md(source):
    CELLS.append(("markdown", source.strip()))


def code(source):
    CELLS.append(("code", source.strip()))


md(r"""
# Лабораторная работа № 5. Свёрточные нейронные сети. Классификация изображений

**Задание.** Реализовать свёрточную сеть с блоками двух типов, подобрать сочетание гиперпараметров для классификации изображений и определить, сколько эпох нужно выбранной модели для достижения accuracy не ниже 90 %.

## Теория

**Свёртка.** Фильтр проходит по изображению. В каждом положении нейрон умножает элементы локального участка на веса фильтра, складывает произведения и прибавляет смещение. Один фильтр образует одну карту признаков. Веса используются во всех положениях, поэтому сеть может обнаружить один и тот же признак в разных местах. В PyTorch `Conv2d` вычисляет взаимную корреляцию без переворота ядра.

**ReLU и MaxPool.** ReLU, $h(x)=\max(0,x)$, добавляет нелинейность. MaxPool оставляет максимум в каждом окне и уменьшает пространственный размер карты. Если размер карты до операции равен $L$, ядро имеет размер $k$, шаг равен $s$, а дополнение с каждой стороны равно $p$, то при единичной дилатации $L_{\mathrm{out}}=\lfloor(L+2p-k)/s\rfloor+1$. У MaxPool в работе $p=0$.

**Обучение.** После свёрточных блоков карты разворачиваются в вектор, а линейный слой выдаёт 10 логитов $z_c$. Предсказание — индекс наибольшего логита. `CrossEntropyLoss` вычисляет $-\log(\exp z_y/\sum_c \exp z_c)$ для истинного класса $y$ с устойчивым вычислением логарифма. Градиенты получаем обратным распространением, веса обновляем Adam по мини-батчам. Одна эпоха — один проход по обучающей выборке. Accuracy — доля верных ответов.

Для обучения и обратного распространения см. §§ 5.4–5.5 пособия А. В. Пролубникова «Машинное обучение. Нейронные сети» (НГУ, 2025).
Документация PyTorch описывает [Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html), [MaxPool2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html) и [MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html).
""")

md(r"""
## 1. Выборка MNIST

Изображение — один канал, $28\times28$ пикселей. Метки — цифры от 0 до 9. Из 60 000 изображений официальной обучающей части случайно откладываем 10 000 для валидации. На оставшихся 50 000 обучаем все модели. Официальный тест (10 000 изображений) используется после выбора конфигурации. Делим интенсивность каждого пикселя на 255.
""")

code(r"""
import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import __version__ as torchvision_version
from torchvision.datasets import MNIST

SEED = 42
BATCH_SIZE = 256
EPOCHS = 5
TARGET = 0.90
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False

HERE = Path.cwd() if Path.cwd().name == 'lab5_cnn' else Path.cwd() / 'lab5_cnn'
DATA_DIR = HERE / 'data'
FIG_DIR = HERE / 'report' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)


def show_figure(name):
    plt.savefig(FIG_DIR / name, dpi=160, bbox_inches='tight')
    plt.show()
    plt.close()


def tensor_dataset(raw, indices=None):
    images, labels = raw.data, raw.targets
    if indices is not None:
        images, labels = images[indices], labels[indices]
    return TensorDataset(images.unsqueeze(1).float().div_(255), labels)


raw_train = MNIST(DATA_DIR, train=True, download=True)
indices = torch.randperm(len(raw_train), generator=torch.Generator().manual_seed(SEED))
train_data = tensor_dataset(raw_train, indices[10000:])
val_data = tensor_dataset(raw_train, indices[:10000])
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)

print(f'PyTorch {torch.__version__}, torchvision {torchvision_version}, {DEVICE}')
print(f'Обучение: {len(train_data):,}; валидация: {len(val_data):,}'.replace(',', ' '))

fig, axes = plt.subplots(2, 5, figsize=(8, 3.4), layout='constrained')
for label, ax in enumerate(axes.flat):
    index = int(torch.where(train_data.tensors[1] == label)[0][0])
    ax.imshow(train_data[index][0][0], cmap='gray', vmin=0, vmax=1)
    ax.set_title(str(label))
    ax.axis('off')
show_figure('fig1_data.png')
""")

md(r"""
## 2. Архитектура сети и план сравнения

* Блок **А** — `Conv2d → ReLU → MaxPool2d`.
* Блок **Б** — `Conv2d → ReLU → Conv2d → ReLU → MaxPool2d`.

В первом блоке 8 выходных каналов, во втором — 16. Размер ядра одинаков у всех свёрток. Шаг `conv_stride` относится к первой свёртке каждого блока. У второй свёртки блока Б шаг равен 1. Для нечётного ядра $k$ берём `padding = k // 2`. Размер и шаг окна MaxPool задаются отдельно. Размер входа линейного слоя вычисляем пробным проходом тензора.

Базовый вариант — А–А, Adam с learning rate $10^{-3}$, свёртка $3\times3$ с шагом 1 и MaxPool $2\times2$ с шагом 2. В каждом из восьми вариантов меняем один параметр базовой конфигурации. Это позволяет сравнить отдельные изменения, сохраняя разбиение, порядок батчей и бюджет в 5 эпох. Победитель — конфигурация с наибольшей accuracy на валидации в конце пятой эпохи. При равенстве выбираем модель с меньшим числом параметров, затем более раннюю в списке. Выбор ограничен проверенными конфигурациями и одним разбиением.
""")

code(r"""
# Настройки одной конфигурации. frozen=True защищает их от случайного изменения.
# В CONFIGS ниже создаём отдельную копию настроек для каждого эксперимента.
@dataclass(frozen=True)
class Config:
    block: str = 'А'          # тип блока А или Б
    blocks: int = 2           # сколько блоков последовательно проходит картинка
    lr: float = 0.001         # шаг обучения Adam, используется в fit()
    conv_kernel: int = 3      # ширина и высота фильтра, здесь 3 × 3
    conv_stride: int = 1      # сдвиг первой свёртки блока по входной карте
    pool_kernel: int = 2      # размер окна MaxPool, здесь 2 × 2
    pool_stride: int = 2      # сдвиг окна MaxPool


def conv_block(in_channels, out_channels, cfg):
    # Получаем число входных карт, число выходных карт и настройки блока.
    # Например, первый блок превращает один канал картинки в 8 карт признаков.
    k = cfg.conv_kernel
    layers = [
        # Каждый выходной канал имеет свой фильтр, охватывающий все входные каналы.
        # Conv2d сам создаёт обучаемые веса и смещения.
        # padding=k//2 добавляет нули по краям. Для нечётного k и stride=1
        # ширина и высота карты после свёртки сохраняются.
        nn.Conv2d(in_channels, out_channels, k, stride=cfg.conv_stride, padding=k // 2),
        # ReLU оставляет положительные отклики и обнуляет отрицательные.
        nn.ReLU(),
    ]
    if cfg.block == 'Б':
        # В блоке Б ещё раз обрабатываем карты перед уменьшением их размера.
        # Вторая свёртка имеет шаг 1 по умолчанию.
        layers.extend([nn.Conv2d(out_channels, out_channels, k, padding=k // 2), nn.ReLU()])
    # Оставляем максимум в каждом окне. При окне 2 и шаге 2 размер уменьшается вдвое.
    layers.append(nn.MaxPool2d(cfg.pool_kernel, stride=cfg.pool_stride))
    # Sequential подаёт выход каждой операции на вход следующей.
    return nn.Sequential(*layers)


class CNN(nn.Module):
    def __init__(self, cfg):
        # Инициализация базового класса PyTorch для хранения слоёв и их параметров.
        super().__init__()
        # Один канал исходного изображения, затем 8 и 16 выходных карт блоков.
        channels = (1, 8, 16)
        self.features = nn.Sequential(*(
            conv_block(channels[i], channels[i + 1], cfg) for i in range(cfg.blocks)
        ))
        # Пробный проход одной картинки из нулей определяет размер выхода блоков.
        # Форма входа — (картинки, каналы, высота, ширина).
        # no_grad отключает расчёт градиентов для этого служебного прохода.
        with torch.no_grad():
            feature_count = self.features(torch.zeros(1, 1, 28, 28)).numel()
        # В базе получаем 16 × 7 × 7 = 784 признака на картинку.
        # Flatten разворачивает карты в вектор, сохраняя отдельные строки батча.
        # Linear имеет свои обучаемые веса и выдаёт 10 оценок цифр — логитов.
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(feature_count, 10))

    def forward(self, x):
        # Именно этот проход вызывается при model(x).
        # Получаем признаки через блоки, затем оценки классов через линейный слой.
        return self.classifier(self.features(x))


# «База» — сеть А → А с конкретными настройками для сравнения остальных вариантов.
# Шаг обучения 0,001. Фильтры 3 × 3, шаг свёртки 1.
# Окно MaxPool 2 × 2, шаг MaxPool 2.
base = Config()
# Всего три архитектуры — А, А → А и Б → Б.
# Девять экспериментов получаются за счёт дополнительных настроек сети А → А.
# replace копирует базу и меняет только указанный параметр.
# Обучаемые веса каждой сети программа подберёт позже в fit().
CONFIGS = {
    # А → А. Два блока А с базовыми настройками, перечисленными выше.
    'База': base,
    # Б → Б. Два блока Б, то есть по две свёртки в каждом блоке.
    'Блок Б': replace(base, block='Б'),
    # А. Один блок А вместо двух, затем выходной слой.
    '1 блок': replace(base, blocks=1),
    # А → А. Уменьшаем шаг обучения до 0,0003 — масштаб поправок весов.
    'LR 0,0003': replace(base, lr=0.0003),
    # А → А. Увеличиваем шаг обучения до 0,003.
    'LR 0,003': replace(base, lr=0.003),
    # А → А. «Ядро 5» означает фильтры 5 × 5 вместо 3 × 3.
    'Ядро 5': replace(base, conv_kernel=5),
    # А → А. Сдвигаем фильтр на 2 пикселя вместо 1.
    'Шаг свёртки 2': replace(base, conv_stride=2),
    # А → А. MaxPool берёт максимум из окна 3 × 3 вместо 2 × 2.
    # Шаг окна остаётся равным 2.
    'Окно 3': replace(base, pool_kernel=3),
    # А → А. Сдвигаем окно MaxPool на 3 пикселя вместо 2.
    # Размер окна остаётся 2 × 2.
    'Шаг пула 3': replace(base, pool_stride=3),
}
""")

md(r"""
### Как картинка проходит через два блока А

Пример для базовой конфигурации с фильтрами 3 × 3, шагом свёртки 1 и MaxPool 2 × 2 с шагом 2.

```text
КАРТИНКА СЕМЁРКИ
Одна таблица 28 × 28 чисел — яркостей пикселей
         │
┌────────▼──── ПЕРВЫЙ БЛОК А ────────────────────┐
│                                               │
│  Слой Conv2d — применяем 8 фильтров             │
│  Получаем 8 таблиц размером 28 × 28            │
│         ↓                                     │
│  Слой ReLU — обнуляем отрицательные числа      │
│  Остаются 8 таблиц размером 28 × 28            │
│         ↓                                     │
│  Слой MaxPool — уменьшаем каждую таблицу       │
│  Получаем 8 таблиц размером 14 × 14            │
│                                               │
└────────┬──────────────────────────────────────┘
         │
┌────────▼──── ВТОРОЙ БЛОК А ────────────────────┐
│                                               │
│  Слой Conv2d — применяем 16 новых фильтров     │
│  Получаем 16 таблиц размером 14 × 14           │
│         ↓                                     │
│  Слой ReLU — обнуляем отрицательные числа      │
│         ↓                                     │
│  Слой MaxPool — уменьшаем каждую таблицу       │
│  Получаем 16 таблиц размером 7 × 7             │
│                                               │
└────────┬──────────────────────────────────────┘
         ↓
Flatten — записываем все числа в один список
16 × 7 × 7 = 784 числа
         ↓
Слой Linear — по этим числам вычисляет 10 оценок
         ↓
Выбираем цифру с максимальной оценкой
Например, 7
```
""")

md(r"""
## 3. Обучение и подбор гиперпараметров

На обучении вызываем `zero_grad → forward → loss → backward → step` для каждого батча. На валидации отключаем вычисление градиентов. Потери усредняем по объектам с учётом размера последнего батча. Сохраняем веса первого достижения 90 % на валидации и веса после пятой эпохи для каждой конфигурации.
""")

code(r"""
# Функция потерь получает 10 логитов и правильную цифру для каждой картинки.
# Она сама вычисляет логарифм softmax. Чем выше вероятность правильной цифры,
# тем меньше ошибка. По умолчанию возвращается средняя ошибка батча.
loss_fn = nn.CrossEntropyLoss()


def run_epoch(model, loader, optimizer=None, collect_predictions=False):
    # С оптимизатором обучаем, без него оцениваем уже имеющиеся веса.
    training = optimizer is not None
    model.train(training)
    loss_sum, correct = 0., 0
    predictions = []
    # Градиенты нужны для обновления весов при обучении.
    with torch.set_grad_enabled(training):
        for x, y in loader:
            # x — картинки (батч, 1, 28, 28), y — правильные цифры.
            # Переносим оба массива на выбранное устройство CPU/GPU.
            # channels_last меняет расположение данных в памяти, форма x сохраняется.
            x = x.to(DEVICE, memory_format=torch.channels_last)
            y = y.to(DEVICE)
            if training:
                # Очищаем градиенты предыдущего батча перед новым вычислением.
                optimizer.zero_grad()
            # Прямой проход. Для каждой картинки получаем 10 оценок классов.
            logits = model(x)
            # Сравниваем оценки с правильными ответами и получаем одно число потерь.
            loss = loss_fn(logits, y)
            if training:
                # Обратное распространение вычисляет производную ошибки по каждому
                # весу фильтров, смещению и весу последнего линейного слоя.
                loss.backward()
                # Adam использует градиенты и свою историю обновлений, чтобы изменить веса.
                optimizer.step()
            # Индекс максимального логита — предсказанная цифра каждой картинки.
            pred = logits.detach().argmax(dim=1)
            # loss — среднее по батчу. Умножаем на число объектов, чтобы потом
            # правильно усреднить по всей выборке, включая неполный последний батч.
            loss_sum += loss.item() * y.numel()
            correct += (pred == y).sum().item()
            if collect_predictions:
                # Сохраняем ответы на CPU для матрицы ошибок и просмотра примеров.
                predictions.append(pred.cpu())

    count = len(loader.dataset)
    # Accuracy — доля совпадений предсказанных цифр с правильными.
    result = dict(loss=loss_sum / count, accuracy=correct / count)
    if collect_predictions:
        result['predictions'] = torch.cat(predictions)
    return result


def copy_weights(model):
    # Отдельная копия всех параметров на CPU сохраняет состояние нужной эпохи.
    # clone нужен, чтобы дальнейшее обучение не изменило сохранённые значения.
    return {name: weight.detach().cpu().clone() for name, weight in model.state_dict().items()}


def fit(cfg):
    # Фиксируем случайность и одинаковый порядок батчей для сравнения конфигураций.
    torch.manual_seed(SEED)
    loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    # Создаём новую сеть с начальными весами для очередного эксперимента.
    model = CNN(cfg).to(DEVICE, memory_format=torch.channels_last)
    # Adam будет обновлять все обучаемые параметры сети с выбранным шагом lr.
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history = []
    threshold_epoch, threshold_weights = None, None
    for epoch in range(1, EPOCHS + 1):
        # Один полный проход обучения, затем проверка на отдельной валидации.
        # При проверке оптимизатор не передаётся, поэтому веса не обновляются.
        train_metrics = run_epoch(model, loader, optimizer)
        val_metrics = run_epoch(model, val_loader)
        history.append(dict(train=train_metrics, val=val_metrics))
        if threshold_epoch is None and val_metrics['accuracy'] >= TARGET:
            # Запоминаем самую первую эпоху достижения 90 % и веса в этот момент.
            threshold_epoch, threshold_weights = epoch, copy_weights(model)

    # Возвращаем историю метрик, число параметров и две версии весов.
    return dict(
        history=history, params=sum(p.numel() for p in model.parameters()),
        threshold_epoch=threshold_epoch, threshold_weights=threshold_weights,
        final_weights=copy_weights(model),
    )


# Каждая конфигурация независимо обучается с нуля на той же выборке.
results = {}
print(f'{"Вариант":<17} {"Блоки":<6} {"LR":>7} {"Conv k/s":>8} {"Pool k/s":>8} '
      f'{"Весов":>7} {"Val, %":>7} {"Эпоха ≥90 %":>11}')
for name, cfg in CONFIGS.items():
    result = results[name] = fit(cfg)
    # Для сравнения берём accuracy в конце пятой эпохи.
    val_acc = result['history'][-1]['val']['accuracy']
    print(f'{name:<17} {cfg.block * cfg.blocks:<6} {cfg.lr:>7g} '
          f'{cfg.conv_kernel:>4}/{cfg.conv_stride:<3} '
          f'{cfg.pool_kernel:>4}/{cfg.pool_stride:<3} '
          f'{result["params"]:>7} {val_acc:>7.2%} {result["threshold_epoch"] or "—":>11}')

# Минус перед accuracy позволяет через min выбрать наибольшую точность.
# При равенстве выбираем меньше параметров, затем первый вариант в порядке словаря.
best_name = min(results, key=lambda n: (
    -results[n]['history'][-1]['val']['accuracy'], results[n]['params']
))
best_cfg, best_result = CONFIGS[best_name], results[best_name]
print(f'Выбрана модель «{best_name}»: {best_cfg}')

# График показывает, как менялась валидационная точность каждого варианта.
# Обучающие метрики в history усреднялись по батчам во время обновления весов,
# валидационные вычислялись после эпохи при зафиксированных весах.
epochs = np.arange(1, EPOCHS + 1)
fig, ax = plt.subplots(figsize=(9.6, 4.5), layout='constrained')
for name, result in results.items():
    ax.plot(epochs, [100 * h['val']['accuracy'] for h in result['history']],
            'o-', label=name, lw=2.6 if name == best_name else 1, ms=4)
ax.axhline(100 * TARGET, color='0.35', linestyle='--', label='Порог 90 %')
ax.set(xlabel='Эпоха', ylabel='Accuracy на валидации, %', xticks=epochs)
ax.grid(alpha=0.25)
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
show_figure('fig2_comparison.png')
""")

md(r"""
## 4. Сколько эпох достаточно и что получается на тесте

Пороговую эпоху определяем по валидации выбранной сети. Затем на официальном тесте оцениваем две заранее зафиксированные версии её весов: при первом достижении порога и после всех пяти эпох. Тестовая метрика на пороговой эпохе служит независимой проверкой этой оценки.

Обучающие метрики на графике усредняются по батчам по ходу обновления весов. Валидационные метрики считаются в конце эпохи с зафиксированными весами.
""")

code(r"""
# Берём официальную тестовую часть MNIST после выбора конфигурации по валидации.
test_data = tensor_dataset(MNIST(DATA_DIR, train=False, download=True))
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)
# Создаём экземпляр выбранной архитектуры. Ниже загрузим в него обученные веса.
model = CNN(best_cfg).to(DEVICE, memory_format=torch.channels_last)

threshold_epoch = best_result['threshold_epoch']
threshold_test = None
if threshold_epoch is not None:
    # Первая проверка — с весами, которые впервые достигли 90 % на валидации.
    model.load_state_dict(best_result['threshold_weights'])
    # Оптимизатора нет, поэтому run_epoch только считает качество.
    threshold_test = run_epoch(model, test_loader)
    threshold_val = best_result['history'][threshold_epoch - 1]['val']['accuracy']
    print(f'Пороговая эпоха: {threshold_epoch}. Валидация: {threshold_val:.2%}. '
          f'Тест: {threshold_test["accuracy"]:.2%}.')
else:
    print(f'Порог {TARGET:.0%} на валидации не достигнут за {EPOCHS} эпох.')

# Вторая проверка — та же архитектура с весами после пяти эпох.
model.load_state_dict(best_result['final_weights'])
# Сохраняем индивидуальные ответы для последующего разбора ошибок.
test = run_epoch(model, test_loader, collect_predictions=True)
print(f'После {EPOCHS} эпох на тесте: accuracy = {test["accuracy"]:.2%}, '
      f'cross-entropy = {test["loss"]:.4f}.')

# Пробная картинка нужна, чтобы вывести размеры карт после каждого блока.
x = torch.zeros(1, 1, 28, 28, device=DEVICE)
# Пропускаем первую размерность — количество картинок в батче.
shapes = [tuple(x.shape[1:])]
with torch.no_grad():
    for block in model.features:
        x = block(x)
        shapes.append(tuple(x.shape[1:]))
print('Формы C × H × W:', ' → '.join('×'.join(map(str, shape)) for shape in shapes), '→ 10 логитов')

# Слева рисуем потери, справа точность. Две линии — обучение и валидация.
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
for part, label in [('train', 'Обучение'), ('val', 'Валидация')]:
    history = [h[part] for h in best_result['history']]
    axes[0].plot(epochs, [h['loss'] for h in history], 'o-', label=label)
    axes[1].plot(epochs, [100 * h['accuracy'] for h in history], 'o-', label=label)
axes[0].set(ylabel='Cross-entropy')
axes[1].set(ylabel='Accuracy, %')
axes[1].axhline(100 * TARGET, color='0.35', linestyle='--', label='Порог 90 %')
for ax in axes:
    ax.set(xlabel='Эпоха', xticks=epochs)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
show_figure('fig3_learning.png')
""")

md(r"""
## 5. Анализ ошибок

В матрице ошибок строки соответствуют истинным цифрам, столбцы — предсказанным. Числа в ячейках — количества изображений. Насыщенность цвета показывает долю внутри строки, поэтому диагональ показывает полноту по каждой цифре. На втором рисунке — первые ошибки в порядке официального теста.
""")

code(r"""
# Получаем тестовые картинки, правильные цифры и предсказания выбранной сети.
images, true = test_data.tensors
# pop извлекает ответы из test, оставляя в нём только числовые метрики для JSON.
pred = test.pop('predictions')
# Кодируем пару цифр числом 10*true+pred. Например, 9 → 7 получает номер 97.
# bincount считает такие пары, reshape превращает 100 счётчиков в таблицу 10 × 10.
# Строка — истинная цифра, столбец — предсказанная.
cm = torch.bincount(10 * true + pred, minlength=100).reshape(10, 10).numpy()
# Номера картинок, на которых ответ сети отличается от метки.
wrong = torch.where(true != pred)[0].tolist()
# Проверяем, что все картинки учтены и диагональ даёт ту же итоговую accuracy.
assert cm.sum() == len(test_data)
assert np.isclose(cm.trace() / cm.sum(), test['accuracy'])
# Полнота класса — верно распознанные картинки этой цифры / все картинки этой цифры.
recall = cm.diagonal() / cm.sum(axis=1)

fig, ax = plt.subplots(figsize=(6.3, 5.2), layout='constrained')
# Цветом показываем долю внутри строки, числами в ячейках — количества объектов.
fractions = cm / cm.sum(axis=1, keepdims=True)
heat = ax.imshow(fractions, cmap='Blues', vmin=0, vmax=1)
fig.colorbar(heat, ax=ax, label='Доля в строке')
for i, j in np.ndindex(cm.shape):
    if cm[i, j]:
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=8,
                color='white' if fractions[i, j] > 0.6 else 'black')
ax.set(xlabel='Предсказанный класс', ylabel='Истинный класс',
       xticks=np.arange(10), yticks=np.arange(10))
show_figure('fig4_confusion.png')

# Показываем до десяти первых ошибочных картинок в порядке тестовой выборки.
fig, axes = plt.subplots(2, 5, figsize=(8, 3.4), layout='constrained')
for ax in axes.flat:
    ax.axis('off')
for index, ax in zip(wrong, axes.flat):
    ax.imshow(images[index, 0], cmap='gray', vmin=0, vmax=1)
    ax.set_title(f'{true[index].item()} → {pred[index].item()}')
show_figure('fig5_errors.png')

# Обнуляем верные ответы на диагонали и ищем три самых частых вида ошибки.
off_diagonal = cm.copy()
np.fill_diagonal(off_diagonal, 0)
pairs = sorted(np.ndindex(cm.shape), key=lambda pair: -off_diagonal[pair])[:3]
print(f'Ошибок: {len(wrong)} из {len(test_data)}.')
for i, j in pairs:
    print(f'{i} → {j}: {cm[i, j]}')
print('Полнота:', ', '.join(f'{i}: {value:.2%}' for i, value in enumerate(recall)))
""")

md(r"""
## Выводы

Сравнение двух типов блоков и остальных параметров дано в таблице в разделе 3. В последней ячейке формируются выводы по текущему запуску и сохраняются числа для отчёта.
""")

code(r"""
# Берём итоговую валидационную точность победителя и разницу с базой.
# Умножение разности долей на 100 даёт разницу в процентных пунктах.
val_acc = best_result['history'][-1]['val']['accuracy']
delta = 100 * (val_acc - results['База']['history'][-1]['val']['accuracy'])
print(f'1. Из {len(CONFIGS)} вариантов выбрана сеть «{best_name}». '
      f'Валидация после {EPOCHS} эпох: {val_acc:.2%}, разница с базой {delta:+.2f} п. п.')
if threshold_epoch is not None:
    print(f'2. Первый результат ≥90 % на валидации — эпоха {threshold_epoch} '
          f'({threshold_val:.2%}). На независимом тесте при тех же весах '
          f'получено {threshold_test["accuracy"]:.2%}.')
else:
    print(f'2. За {EPOCHS} эпох на валидации порог 90 % не достигнут.')
print(f'3. После {EPOCHS} эпох на тесте правильно классифицировано '
      f'{int(cm.trace())} из {len(test_data)} изображений ({test["accuracy"]:.2%}).')
print('4. Подбор выполнен на одном разбиении и одном seed. '
      'Взаимодействия гиперпараметров и разброс по запускам не измерялись.')

# Собираем настройки и результаты для отчёта Word.
# asdict переводит Config в словарь, tolist переводит массивы в списки для JSON.
# В results выбираем историю и числа, а веса сетей оставляем в памяти ноутбука.
tables = dict(
    seed=SEED, epochs=EPOCHS, batch_size=BATCH_SIZE, target=TARGET,
    sizes=dict(train=len(train_data), val=len(val_data), test=len(test_data)),
    environment=dict(torch=str(torch.__version__), torchvision=torchvision_version, device=str(DEVICE)),
    configs={name: asdict(cfg) for name, cfg in CONFIGS.items()},
    results={
        name: {key: result[key] for key in ('history', 'params', 'threshold_epoch')}
        for name, result in results.items()
    },
    best=best_name, shapes=shapes, threshold_test=threshold_test, test=test,
    confusion=cm.tolist(), recall=recall.tolist(),
    common_errors=[[i, j, int(cm[i, j])] for i, j in pairs],
)
# make_report.py читает этот файл и использует те же числа, что выведены выше.
(HERE / 'report' / 'tables.json').write_text(
    json.dumps(tables, ensure_ascii=False, indent=1), encoding='utf-8'
)
""")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    here = Path(__file__).resolve().parent
    os.chdir(here)
    cells, namespace = [], {"__name__": __name__}
    count = 0
    started = time.perf_counter()

    def capture_show():
        for number in plt.get_fignums():
            with io.BytesIO() as buffer:
                plt.figure(number).savefig(buffer, format="png", dpi=100, bbox_inches="tight")
                png = base64.b64encode(buffer.getvalue()).decode("ascii")
            outputs.append(dict(output_type="display_data", metadata={}, data={"image/png": png}))
        plt.close("all")

    original_show = plt.show
    plt.show = capture_show
    try:
        for i, (kind, source) in enumerate(CELLS):
            cell = dict(cell_type=kind, id=f"lab5-{i:03d}", metadata={}, source=source)
            if kind == "code":
                count += 1
                outputs = []
                buffer = io.StringIO()
                with contextlib.redirect_stdout(buffer):
                    exec(compile(source, f"<cell-{count}>", "exec"), namespace)
                if buffer.getvalue():
                    outputs.insert(0, dict(output_type="stream", name="stdout", text=buffer.getvalue()))
                cell.update(execution_count=count, outputs=outputs)
                print(f"Ячейка {count}: OK ({time.perf_counter() - started:.1f} с)", flush=True)
            cells.append(cell)
    finally:
        plt.show = original_show
        plt.close("all")

    notebook = dict(
        cells=cells, nbformat=4, nbformat_minor=5,
        metadata={
            "kernelspec": dict(display_name="Python 3", language="python", name="python3"),
            "language_info": dict(name="python", version=platform.python_version()),
        },
    )
    path = here / "lab5_cnn.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"OK: {path.name}, {len(cells)} ячеек, {time.perf_counter() - started:.1f} с")


if __name__ == "__main__":
    main()

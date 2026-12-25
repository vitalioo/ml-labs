"""Собирает и выполняет ноутбук с экспериментами по автоэнкодерам."""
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
# Лабораторная работа № 7. Автоэнкодеры
**Цель.** Узнать, какие детали цифры или предмета одежды можно восстановить из короткого числового описания и можно ли получить новое изображение, если исходной картинки нет.

По заданию 7 сравниваем полносвязный автоэнкодер (AE) и вариационный автоэнкодер (VAE) на MNIST и FashionMNIST. Сначала выбираем архитектуру по ошибке очистки, затем настраиваем шаг обучения и число эпох. В конце проверяем восстановление на отдельном тесте и сравниваем генерацию.

**Как читать метрику.** Средняя квадратичная ошибка MSE усредняет $(\hat x_i-x_i)^2$ по пикселям и изображениям. Если вместо чистой яркости 0,8 сеть вернула 0,6, вклад этого пикселя равен 0,04. Чем меньше MSE, тем ближе результат к чистой картинке.

Для повторного запуска в этом проекте используйте ядро **Lab 6 (CUDA - RTX 5060)**. Сохранённые выводы можно читать без запуска.
""")

md(r"""
## 1. Данные и устройство вычислений
Каждую картинку 28 × 28 разворачиваем в строку из 784 чисел и делим яркости на 255. Из официальной обучающей части случайно выделяем 5 000 изображений для валидации. Остальные 55 000 используются для обновления весов. Официальный тест открываем после подбора. Метки классов нужны только для иллюстраций.
""")

code(r"""
from pathlib import Path
from copy import deepcopy
import json, math
import matplotlib.pyplot as plt  # Графики и изображения.
import torch
from torch import nn
from torchvision.datasets import MNIST, FashionMNIST  # Два набора из задания.

HERE = Path.cwd()
if HERE.name != "lab7_autoencoders":
    HERE = HERE / "lab7_autoencoders"  # Запуск из корня проекта или папки лабы.
FIG = HERE / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Устройство для всех моделей.
SEED, BATCH = 42, 512
torch.set_num_threads(4)
print("PyTorch", torch.__version__, "| устройство", DEVICE)  # Проверку градиента выполним при обучении.
if DEVICE.type == "cuda":
    print(torch.cuda.get_device_name(DEVICE), "| CUDA", torch.version.cuda)

FashionMNIST.mirrors = ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"]
mnist_cache = HERE.parent / "lab5_cnn" / "data"
sources = {"MNIST": (MNIST, mnist_cache if (mnist_cache / "MNIST/raw/train-images-idx3-ubyte").is_file() else HERE / "data"),
           "FashionMNIST": (FashionMNIST, HERE / "data")}  # Скачивание требуется лишь при первом запуске.

def pixels(images):
    return images.to(DEVICE, dtype=torch.float32).reshape(-1, 784) / 255  # Диапазон от 0 до 1.

train, valid = {}, {}
for dataset, (reader, root) in sources.items():
    data = reader(root, train=True, download=True)
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(SEED))  # Одинаковое разбиение для всех вариантов.
    valid[dataset] = pixels(data.data[order[:5000]])
    train[dataset] = pixels(data.data[order[5000:]])
    print(dataset, "| обучение", len(train[dataset]), "| валидация", len(valid[dataset]), "| пикселей", train[dataset].shape[1])
""")

md(r"""
## 2. Три способа испортить картинку
Для равномерного шума прибавляем к каждому пикселю случайное число из $[-\sqrt3\sigma,\sqrt3\sigma]$, для нормального — число из $N(0,\sigma^2)$. Выбрали $\sigma=0{,}35$: до ограничения яркостей дисперсия двух добавок одинакова. Пятно заменяет квадрат 10 × 10 на случайно выбранные чёрные или белые пиксели одного цвета для всего квадрата. Положение квадрата случайно для каждой картинки. Пятно меняет 100 из 784 позиций, поэтому сравним также исходную ошибку каждого повреждения.

При обучении в каждом перемешанном батче примерно четверть примеров остаётся чистой, остальные три четверти получают по одному типу шума. Цель во всех случаях — исходная чистая картинка. На валидации подаём все четыре версии каждого изображения с фиксированным шумом.
""")

code(r"""
KINDS = ("Чистый вход", "Равномерный", "Нормальный", "Пятно")
SIGMA, SIDE = 0.35, 10  # Выбранные сила шума и сторона квадрата.

def generator(seed):
    return torch.Generator(device=DEVICE).manual_seed(seed)  # Отдельный поток случайных чисел.

def damage(x, kind, rng):
    if kind == "Чистый вход":
        return x  # Чистые пиксели служат контролем.
    if kind == "Равномерный":
        u = torch.rand(x.shape, device=DEVICE, generator=rng)
        return (x + (2*u - 1) * math.sqrt(3) * SIGMA).clamp(0, 1)  # После сложения ограничиваем яркость.
    if kind == "Нормальный":
        e = torch.randn(x.shape, device=DEVICE, generator=rng)
        return (x + SIGMA * e).clamp(0, 1)  # Независимая добавка к каждому пикселю.

    # Для каждой картинки выбираем верхний левый угол и цвет одного квадрата.
    top, left = torch.randint(29-SIDE, (2, len(x), 1, 1), device=DEVICE, generator=rng)
    axis = torch.arange(28, device=DEVICE)
    rows = (axis[:, None] >= top) & (axis[:, None] < top + SIDE)  # Маска строк пятна.
    cols = (axis >= left) & (axis < left + SIDE)
    color = torch.randint(2, (len(x), 1, 1), device=DEVICE, generator=rng)
    return torch.where(rows & cols, color, x.view(-1, 28, 28)).flatten(1)  # Остальные пиксели сохраняем.

def versions(x, seed):
    return {k: damage(x, k, generator(seed+i)) for i, k in enumerate(KINDS)}

def finish(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=155, bbox_inches="tight")  # Тот же рисунок попадёт в отчёт.
    plt.show()

val_inputs = {d: versions(x, 1701) for d, x in valid.items()}
fig, axes = plt.subplots(2, 4, figsize=(8, 3.6))
for row, d in enumerate(sources):
    for col, k in enumerate(KINDS):
        ax = axes[row, col]
        ax.imshow(val_inputs[d][k][0].cpu().view(28, 28), cmap="gray", vmin=0, vmax=1)  # Один объект во всей строке.
        ax.set(xticks=[], yticks=[])
        if row == 0: ax.set_title(k)
        if col == 0: ax.set_ylabel(d)  # Подпись набора слева.
finish(fig, "01_noise.png")
""")

md(r"""
## 3. Кодер и декодер
Обе сети полносвязные. Кодер переводит 784 яркости в короткий вектор, декодер по нему восстанавливает 784 яркости. Внутри сети ReLU заменяет отрицательные значения нулями, а сигмоида на выходе ограничивает яркость интервалом от 0 до 1. Например, конфигурация «База» имеет путь 784 → 128 → 16 → 128 → 784.

AE передаёт декодеру один код. VAE вычисляет для каждой координаты среднее $\mu$ и логарифм дисперсии $\log\sigma_z^2$. При обучении берём $z=\mu+\exp(0{,}5\log\sigma_z^2)\varepsilon$, где $\varepsilon\sim N(0,I)$. Такая запись позволяет вычислить градиент через случайный код. При проверке восстановления используем $\mu$, чтобы результат одной картинки не менялся от повторного розыгрыша.

Для AE минимизируем MSE. Для VAE прибавляем $KL/784$, где $KL=\frac12\sum_j(\mu_j^2+\exp(\log\sigma_j^2)-1-\log\sigma_j^2)$ в среднем по батчу. KL штрафует отклонение распределения кода от стандартного нормального. Деление на 784 приводит сумму штрафа к масштабу ошибки на пиксель. Для сравнения моделей измеряем только MSE восстановления.

Следующая ячейка описывает слои и операции. Изображения через сеть при её выполнении ещё не проходят.
""")

code(r"""
def hidden_stack(start, widths):
    layers = []
    for width in widths:
        layers.extend([nn.Linear(start, width), nn.ReLU()])  # Один скрытый полносвязный слой.
        start = width
    return nn.Sequential(*layers)

class Autoencoder(nn.Module):
    def __init__(self, family, widths, latent):
        super().__init__()
        self.encoder = hidden_stack(784, widths)  # Размеры задаём снаружи.
        self.center = nn.Linear(widths[-1], latent)
        self.logvar = nn.Linear(widths[-1], latent) if family == "VAE" else None  # Вторая ветвь нужна VAE.
        self.decoder = nn.Sequential(hidden_stack(latent, widths[::-1]),
                                     nn.Linear(widths[0], 784), nn.Sigmoid())  # Зеркальный декодер.

    def forward(self, x):
        h = self.encoder(x)
        mu = self.center(h)  # Для AE это сам код, для VAE — его среднее.
        z, kl = mu, x.new_zeros(())
        if self.logvar is not None and self.training:
            lv = self.logvar(h)
            z = mu + (0.5 * lv).exp() * torch.randn_like(mu)  # Случайный код с градиентом по mu и lv.
            kl = 0.5 * (mu.square() + lv.exp() - 1 - lv).sum(1).mean()
        return self.decoder(z), kl  # На валидации и тесте декодируем mu.
""")

md(r"""
## 4. Условия сравнения и цикл обучения
Внутри каждой пары «набор × тип сети» обучаем пять архитектур. Относительно базы меняется только указанная настройка. При изменении ширины или глубины меняется и число обучаемых весов и смещений. Батч, Adam, данные, порядок изображений и случайные повреждения одинаковы. У AE и VAE одинаковы ширина и длина кода для одноимённых вариантов, у VAE дополнительно обучается ветвь дисперсии.

Для выбора архитектуры обучаем каждый вариант 6 эпох с шагом 0,001. Критерий — среднее трёх валидационных MSE по испорченным входам после шестой эпохи. Чистый вход оцениваем отдельно. Число эпох, длина кода и шаг обучения — настройки, заданные нами. Веса слоёв и смещения подбирает Adam по обучающим примерам.
""")

code(r"""
ARCH = {"База": ((128,), 16), "Код из 8 чисел": ((128,), 8),
        "Код из 32 чисел": ((128,), 32), "Слой шириной 256": ((256,), 16),
        "Два слоя по 128": ((128, 128), 16)}  # Скрытые слои с каждой стороны и размер кода.
FAMILIES = ("AE", "VAE")
for name, (widths, latent) in ARCH.items():
    print(f"{name:20} | слои кодера {widths} | длина кода {latent}")  # Декодер симметричен.

@torch.no_grad()
def evaluate(model, clean, inputs):
    model.eval()
    metrics = {}
    for kind, images in inputs.items():
        total = torch.zeros((), device=DEVICE)
        for start in range(0, len(clean), 1024):  # Последний батч может быть короче.
            target = clean[start:start+1024]
            restored, _ = model(images[start:start+1024])
            total += (restored - target).square().sum()  # Сумма по всем пикселям батча.
        metrics[kind] = total.item() / clean.numel()
    metrics["Среднее"] = sum(metrics[k] for k in KINDS[1:]) / 3  # Три вида порчи с равным весом.
    return metrics
""")

code(r"""
def fit(dataset, family, arch, lr, epochs, checkpoints=()):
    torch.manual_seed(SEED)
    widths, latent = ARCH[arch]
    net = Autoencoder(family, widths, latent).to(DEVICE)  # Создаём новую сеть для каждого опыта.
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    order_rng, noise_rng = generator(111), generator(222)  # Независимы от розыгрыша кода VAE.
    x = train[dataset]
    history, weights = [], {}
    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.randperm(len(x), generator=order_rng, device=DEVICE)  # Одна перестановка на эпоху.
        for step, indices in enumerate(order.split(BATCH)):
            target = x[indices]
            parts = target.tensor_split(4)  # Четверти перемешанного батча получают разные входы.
            noisy = torch.cat([damage(p, k, noise_rng) for p, k in zip(parts, KINDS)])
            restored, kl = net(noisy)
            loss = (restored - target).square().mean() + kl / 784  # Для AE добавка равна нулю.
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()  # Adam изменил обучаемые веса.
            if epoch == 1 and step == 0:
                grad = net.center.weight.grad
                assert grad.device == restored.device == target.device  # Реальные тензоры первого шага.
                evidence = f"выход {restored.device}, градиент {grad.device}, норма {grad.norm().item():.5f}"
        history.append(evaluate(net, valid[dataset], val_inputs[dataset]))
        if epoch in checkpoints:
            weights[epoch] = deepcopy(net.state_dict())  # Снимок для финальной проверки выбранной эпохи.
    return history, weights, sum(p.numel() for p in net.parameters()), evidence
""")

md(r"""
## 5. Как размер кода, ширина и глубина влияют на очистку
В таблице для каждой архитектуры приводятся ошибка на чистом входе, на каждом виде порчи и среднее по трём видам порчи. Победителя выбираем отдельно для каждой пары «набор × тип сети», чтобы подобрать шаг и число эпох и для AE, и для VAE.
""")

code(r"""
search, chosen = {}, {}
for d in sources:
    for f in FAMILIES:
        rows = {}
        print(f"\n{d} · {f} | валидация после 6 эпох")
        print("Вариант              Параметры    Чистый    Равном.   Нормал.     Пятно   Среднее")
        for name in ARCH:
            h, _, n, evidence = fit(d, f, name, 0.001, 6)
            rows[name] = {"mse": h[-1], "params": n}  # Число весов включает смещения.
            values = " ".join(f"{v:9.5f}" for v in h[-1].values())
            print(f"{name:21} {n:8d} {values}")
            if name == "База": print("  Первый шаг:", evidence)  # Подтверждение работы сети на выбранном устройстве.
        winner = min(rows, key=lambda name: rows[name]["mse"]["Среднее"])
        search[d, f], chosen[d, f] = rows, winner
        print(f"Для подбора шага и эпох берём «{winner}»: минимальная средняя MSE {rows[winner]['mse']['Среднее']:.5f}.")
""")

md(r"""
## 6. Как шаг Adam и число эпох влияют на ошибку
У каждой из четырёх выбранных архитектур сравним три шага Adam при одинаковой инициализации, порядке батчей и повреждениях. Для каждого шага сохраняем веса после 4, 8 и 12 эпох одного и того же обучения. Сравнение столбцов одной строки показывает эффект продолжения обучения, сравнение строк в одном столбце — эффект шага. Из девяти сочетаний выбираем минимум средней валидационной MSE по шумам.
""")

code(r"""
RATES, STOPS = (0.0005, 0.001, 0.002), (4, 8, 12)
curves, selection, models = {}, {}, {}
for d in sources:
    for f in FAMILIES:
        arch = chosen[d, f]
        print(f"\n{d} · {f} · {arch}\nШаг Adam      4 эпохи    8 эпох   12 эпох")
        scores, saved = {}, {}
        for lr in RATES:
            h, states, _, _ = fit(d, f, arch, lr, max(STOPS), STOPS)  # Один длинный запуск для трёх срезов.
            curves[d, f, lr] = [row["Среднее"] for row in h]
            for epoch in STOPS:
                scores[lr, epoch] = h[epoch-1]["Среднее"]
                saved[lr, epoch] = states[epoch]  # Именно эти веса затем проверим на тесте.
            print(f"{lr:8.4f} " + " ".join(f"{scores[lr, e]:9.5f}" for e in STOPS))
        key = min(scores, key=scores.get)
        net = Autoencoder(f, *ARCH[arch]).to(DEVICE)
        net.load_state_dict(saved[key])
        models[d, f] = net.eval()  # У VAE используем средний код при восстановлении.
        selection[d, f] = dict(arch=arch, lr=key[0], epoch=key[1], val=scores[key])
        print(f"Выбраны шаг {key[0]} и эпоха {key[1]}, валидационная MSE {scores[key]:.5f}.")
""")

code(r"""
fig, axes = plt.subplots(2, 2, figsize=(9, 5.7), sharex=True)
for row, d in enumerate(sources):
    for col, f in enumerate(FAMILIES):
        ax = axes[row, col]
        for lr in RATES:
            ax.plot(range(1, 13), curves[d, f, lr], label=f"{lr:g}")  # Средняя валидационная ошибка по шумам.
        best = selection[d, f]
        ax.scatter(best["epoch"], best["val"], c="black", s=25, zorder=4)
        ax.set(title=f"{d} · {f}", ylabel="MSE", xticks=[1, 4, 8, 12])  # Точка отмечает выбор из 4, 8 и 12 эпох.
        ax.grid(alpha=0.2)
        if row == 1: ax.set_xlabel("Эпоха")
axes[0, 0].legend(title="Шаг Adam", fontsize=8)
finish(fig, "02_learning.png")
""")

md(r"""
**Что видно на цифрах MNIST.** Слева, у обычного AE, к 12-й эпохе ниже всех сиреневая линия: шаг **0,002** дал ошибку **0,02097**. Справа, у VAE, сиреневая тоже начиналась ниже жёлтой. Но к 12-й эпохе жёлтая опустилась ниже: у шага **0,001** ошибка **0,02671**, а у шага **0,002** — **0,02737**. Получается, что шаг, который быстрее снижал ошибку в начале, к концу обучения может уступить другому.
""")

md(r"""
## 7. Восстановление на независимом тесте
Для каждой из 10 000 тестовых картинок создаём четыре входа. Сравниваем результат сети с одним и тем же чистым оригиналом. Строка «Сам вход» показывает MSE до обработки. Если ошибка сети ниже этой строки, очистка помогла. Для чистого входа исходная ошибка равна нулю, а ошибка сети показывает потери при сжатии. Тестовые шумы зафиксированы отдельно от валидационных.
""")

code(r"""
tests, test_inputs, labels, test_scores = {}, {}, {}, {}
for d, (reader, root) in sources.items():
    data = reader(root, train=False, download=True)
    x = tests[d] = pixels(data.data)
    labels[d] = data.targets  # Фиксированный выбор примеров для рисунка.
    views = test_inputs[d] = versions(x, 2901)
    baseline = {k: (v-x).square().mean().item() for k, v in views.items()}
    baseline["Среднее"] = sum(baseline[k] for k in KINDS[1:]) / 3  # Один ориентир до очистки.
    test_scores[d] = {"Сам вход": baseline}
    for f in FAMILIES:
        test_scores[d][f] = evaluate(models[d, f], x, views)
    print(f"\n{d} · тест, {len(x)} объектов\n               Чистый   Равном.   Нормал.     Пятно   Среднее")
    for name, scores in test_scores[d].items():
        print(f"{name:11}" + " ".join(f"{v:9.5f}" for v in scores.values()))
""")

code(r"""
@torch.no_grad()
def examples(d):
    # Для цифр показываем закрытый штрих: чёрное пятно стёрло хотя бы 12 светлых пикселей.
    # Для одежды берём первые тестовые примеры классов 0 и 7. Выходы сетей при выборе не используем.
    eligible = torch.ones_like(labels[d], dtype=torch.bool)
    if d == "MNIST":
        erased = (tests[d] > 0.5) & (test_inputs[d]["Пятно"] == 0)
        eligible = (erased.sum(1) >= 12).cpu()  # Критерий действует только для иллюстрации.
    ids = [int(((labels[d] == cls) & eligible).nonzero()[0].item()) for cls in (0, 7)]
    fig, axes = plt.subplots(3, 8, figsize=(11, 4.4))
    for block, idx in enumerate(ids):
        for pos, k in enumerate(KINDS):
            x = test_inputs[d][k][idx:idx+1]
            images = [x] + [models[d, f](x)[0] for f in FAMILIES]  # Вход и два восстановления.
            for row, tensor in enumerate(images):
                col = 4 * block + pos
                ax = axes[row, col]
                ax.imshow(tensor.view(28, 28).cpu(), cmap="gray", vmin=0, vmax=1)
                ax.set(xticks=[], yticks=[])
                if row == 0: ax.set_title(("Чистый", "Равном.", "Нормал.", "Пятно")[pos], fontsize=9)
                if col == 0: ax.set_ylabel(("Вход", "AE", "VAE")[row])
    fig.suptitle(d + " · тестовые примеры классов 0 и 7")
    finish(fig, "03_restore_" + d + ".png")

for d in sources:
    examples(d)  # Отдельный рисунок для цифр и для одежды.
""")

md(r"""
## 8. Генерация из случайных точек
При генерации на вход декодеру подаём случайный вектор, кодер для новой картинки не используется. Для VAE берём $z\sim N(0,I)$ — это распределение заложено в обучение. У AE такого требования нет. Поэтому проверим два варианта для одного декодера AE: стандартную нормаль и нормальное распределение со средним и ковариацией кодов 4 096 **обучающих** картинок. Ковариация учитывает, какие координаты обычно меняются вместе. Все три способа используют одинаковое правило получения случайных чисел.

В каждой серии генерируем 512 изображений и показываем первые десять без отбора. Для грубой количественной проверки находим для каждого ближайшую из одних и тех же 4 096 обучающих картинок по RMSE пикселей. Второе число — средняя RMSE между 256 парами внутри серии: малая величина может означать, что картинки почти одинаковы. Для масштаба так же оцениваем 512 настоящих тестовых изображений. Эти расстояния зависят от яркости и положения предмета, поэтому узнаваемость проверяем также по рисунку.
""")

code(r"""
@torch.no_grad()
def generate(d):
    reference = train[d][:4096]  # Обучающие объекты в случайном порядке после разбиения.
    ae, vae = (models[d, f] for f in FAMILIES)
    codes = ae.center(ae.encoder(reference))
    center, cov = codes.mean(0), torch.cov(codes.T)  # Среднее и полная ковариация кодов AE.
    factor = torch.linalg.cholesky(cov + 1e-5 * torch.eye(len(center), device=DEVICE))
    def points(dim):
        return torch.randn((512, dim), generator=generator(431), device=DEVICE)  # Фиксированный набор случайных точек.
    z = points(len(center))
    batches = {"AE · N(0,I)": ae.decoder(z),
               "AE · по кодам": ae.decoder(center + z @ factor.T),
               "VAE · N(0,I)": vae.decoder(points(vae.center.out_features)),
               "Реальные": tests[d][:512]}  # Контроль из тестовой части.

    fig, axes = plt.subplots(4, 10, figsize=(10, 4.5))
    scores = {}
    for row, (name, images) in enumerate(batches.items()):
        nearest = torch.cdist(images, reference).min(1).values / 28  # 28 = корень из 784 пикселей.
        paired = (images[::2] - images[1::2]).square().mean(1).sqrt()
        scores[name] = [nearest.mean().item(), paired.mean().item()]
        print(f"{name:16} {scores[name][0]:9.4f} {scores[name][1]:11.4f}")
        for col, ax in enumerate(axes[row]):
            ax.imshow(images[col].view(28, 28).cpu(), cmap="gray", vmin=0, vmax=1)
            ax.set(xticks=[], yticks=[])
            if col == 0: ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle(d + " · случайные изображения и тестовые примеры")
    finish(fig, "04_generate_" + d + ".png")
    return scores

generation = {}
for d in sources:
    print(f"\n{d}              До соседа  Между парами")
    generation[d] = generate(d)  # Для каждого набора свой декодер и свой эталон.
""")

md(r"""
## 9. Выводы
Сопоставим результаты подбора, очистки и генерации. Все числа ниже программа берёт из текущего запуска.
""")

code(r"""
for d in sources:
    print(f"\n{d}")
    for f in FAMILIES:
        b = selection[d, f]
        scores = test_scores[d][f]
        base = test_scores[d]["Сам вход"]
        gain = 100 * (1 - scores["Среднее"] / base["Среднее"])  # Снижение относительно испорченного входа.
        hardest = max(KINDS[1:], key=scores.get)
        print(f"{f}: «{b['arch']}», шаг {b['lr']}, {b['epoch']} эпох. На тесте средняя MSE {scores['Среднее']:.5f}, "
              f"снижение на {gain:.1f} %. Наибольшая ошибка при порче «{hardest}» ({scores[hardest]:.5f}).")
    for k in KINDS[1:]:
        print(f"  {k}: до очистки {base[k]:.5f}; после AE {test_scores[d]['AE'][k]:.5f}; после VAE {test_scores[d]['VAE'][k]:.5f}.")
    print("Разнообразие по расстоянию между парами (RMSE):",
          ", ".join(f"{name} {v[1]:.3f}" for name, v in generation[d].items()))
print("\nРезультаты относятся к выбранной силе шума, одному разбиению и одному запуску каждой конфигурации.")

tables = {d: {"arch": {f: search[d, f] for f in FAMILIES},
              "choice": {f: selection[d, f] for f in FAMILIES},
              "curves": {f: {str(lr): curves[d, f, lr] for lr in RATES} for f in FAMILIES},
              "test": test_scores[d], "generation": generation[d]} for d in sources}
(HERE / "report" / "tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=2), encoding="utf-8")  # Те же числа для отчёта.
""")

md(r"""
**Что видно в результатах.** После шести эпох более широкий слой дал наименьшую среднюю ошибку очистки во всех четырёх сравнениях. Изменение длины кода подействовало по-разному: у AE переход от 8 к 32 координатам улучшил восстановление на обоих наборах, а у VAE ошибка выросла. Дополнительный слой по 128 узлов при том же бюджете уступил базе. Для обеих сетей лучшим из трёх проверенных сроков оказались 12 эпох. У AE победил шаг 0,002, а у VAE — 0,001.

**Восстановление.** На тесте AE сохранил больше деталей. У кроссовка на FashionMNIST видна подошва, а у VAE верх и подошва почти сливаются. Белое пятно над кроссовком устранили обе сети. Надпись на футболке плохо читается даже при чистом входе: сжатие в 16 чисел теряет мелкие детали. При выбранной силе шума пятно дало самую высокую остаточную MSE во всех четырёх случаях.

**Генерация.** При выборке из стандартной нормали AE дал бледные, плохо различимые цифры. У того же декодера после учёта распределения обучающих кодов появились заметно более контрастные штрихи, а среднее расстояние между парами выросло с 0,129 до 0,297. VAE сразу дал узнаваемые цифры и силуэты обуви из стандартной нормали, хотя мелкие детали размыты. Малое расстояние до ближайшей реальной картинки само по себе не гарантирует читаемости: бледные цифры первой строки MNIST ближе к соседям, чем более контрастные цифры второй.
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
            cell = dict(cell_type=kind, id=f"lab7-{i:03d}", metadata={}, source=source.splitlines(keepends=True))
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
            "kernelspec": dict(display_name="Lab 6 (CUDA - RTX 5060)", language="python", name="ml-labs-lab6-cuda"),
            "language_info": dict(name="python", version=platform.python_version()),
        },
    )
    path = here / "lab7_autoencoders.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"OK: {path.name}, {len(cells)} ячеек, {time.perf_counter() - started:.1f} с")


if __name__ == "__main__":
    main()

"""Регрессия y = cos(2πx) с готовой или пользовательской активацией."""

import argparse

import numpy as np

from mininn import Activation, Linear, MSELoss, SGD, Sequential, Sigmoid, Tanh


def cosine(x):
    return np.cos(2 * np.pi * x)


def make_sample(size, rng):
    x = rng.uniform(0, 1, (size, 1))
    y = cosine(x) + rng.normal(0, 0.2, x.shape)
    return x, y


def scale(x):
    # Как в лабораторной, переводим вход из [0, 1] в [-1, 1].
    return 2 * x - 1


def build_model(activation):
    # Новый генератор для каждой модели даёт одинаковые стартовые веса.
    rng = np.random.default_rng(42)
    return Sequential(
        Linear(1, 3, rng=rng),
        activation,
        Linear(3, 1, rng=rng),
    )


def train(model, x, y, epochs=10_000, lr=0.05):
    loss_fn = MSELoss()
    optimizer = SGD(model.parameters(), lr=lr)
    history = []

    for _ in range(epochs):
        prediction = model.forward(x)
        history.append(loss_fn.forward(prediction, y))

        grad_prediction = loss_fn.backward()
        model.backward(grad_prediction)
        optimizer.step()

    history.append(loss_fn.forward(model.forward(x), y))
    return history


def plot_results(x_train, y_train, grid, results, save_path=None):
    import matplotlib.pyplot as plt

    fig, (curve, error) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    curve.scatter(x_train, y_train, color="0.60", s=20, label="Обучающие точки")
    curve.plot(grid, cosine(grid), color="0.2", linestyle=":", linewidth=2, label="Точный косинус")
    styles = {"tanh": ("#0072B2", "-"), "sigmoid": ("#C45100", "--"), "relu": ("#00866A", "-.")}
    for name, (prediction, history) in results.items():
        color, linestyle = styles[name]
        curve.plot(grid, prediction, color=color, linestyle=linestyle, label=name)
        error.semilogy(history, color=color, linestyle=linestyle, label=name)
    curve.set(xlabel="x", ylabel="y", title="Приближение косинуса")
    error.set(xlabel="Число шагов SGD", ylabel="MSE", title="Ошибка на обучающей выборке")
    for axis in fig.axes:
        axis.legend()
    if save_path is None:
        plt.show()
    else:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activation", choices=("both", "tanh", "sigmoid", "relu"), default="both",
                        help="выбор активации (both сравнивает tanh и sigmoid)")
    plot_options = parser.add_mutually_exclusive_group()
    plot_options.add_argument("--no-plot", action="store_true", help="вывести только численные результаты")
    plot_options.add_argument("--save-plot", metavar="FILE", help="сохранить график в файл")
    args = parser.parse_args()

    data_rng = np.random.default_rng(42)
    x_train, y_train = make_sample(30, data_rng)
    x_test, y_test = make_sample(500, data_rng)
    grid = np.linspace(0, 1, 400).reshape(-1, 1)

    activations = {
        "tanh": Tanh(),
        "sigmoid": Sigmoid(),
        "relu": Activation(lambda x: np.maximum(x, 0), lambda x: x > 0),
    }
    names = ("tanh", "sigmoid") if args.activation == "both" else [args.activation]
    results = {}
    print(f"{'Активация':<12} {'MSE до обучения':>17} {'MSE после обучения':>20} {'MSE на тесте':>16}")
    for name in names:
        model = build_model(activations[name])
        history = train(model, scale(x_train), y_train)
        test_mse = MSELoss().forward(model.forward(scale(x_test)), y_test)
        print(f"{name:<12} {history[0]:17.5f} {history[-1]:20.5f} {test_mse:16.5f}")
        results[name] = model.forward(scale(grid)), history

    if not args.no_plot:
        plot_results(x_train, y_train, grid, results, args.save_plot)


if __name__ == "__main__":
    main()

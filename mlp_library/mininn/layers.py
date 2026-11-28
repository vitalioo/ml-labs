"""Полносвязный слой и функции активации. Строки массивов — объекты выборки."""

from abc import ABC, abstractmethod

import numpy as np


class Parameter:
    """Обучаемый массив и градиент функции потерь по нему."""

    def __init__(self, value):
        self.value = np.asarray(value, dtype=float)
        self.grad = np.zeros_like(self.value)


class Layer(ABC):
    @abstractmethod
    def forward(self, x):
        """Вычислить выход слоя и запомнить данные для backward."""

    @abstractmethod
    def backward(self, grad_output):
        """Принять dL/d(выход) и вернуть dL/d(вход)."""

    def parameters(self):
        return ()


def _check_gradient(grad_output, expected_shape):
    grad_output = np.asarray(grad_output, dtype=float)
    if grad_output.shape != expected_shape:
        raise ValueError(f"Ожидается градиент формы {expected_shape}, получен {grad_output.shape}")
    return grad_output


class Linear(Layer):
    def __init__(self, in_features, out_features, *, rng=None):
        if in_features < 1 or out_features < 1:
            raise ValueError("Число входов и выходов должно быть положительным")
        if rng is None:
            rng = np.random.default_rng()
        # Та же инициализация, что в лабораторной № 4.
        self.weight = Parameter(rng.normal(0, 2 / np.sqrt(in_features), (in_features, out_features)))
        self.bias = Parameter(rng.normal(0, 1, out_features))
        self._input = None

    def forward(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.weight.value.shape[0]:
            raise ValueError(f"Ожидается матрица с числом признаков {self.weight.value.shape[0]}")
        output = x @ self.weight.value + self.bias.value
        self._input = x
        return output

    def backward(self, grad_output):
        if self._input is None:
            raise RuntimeError("Перед backward вызовите forward")
        grad_output = _check_gradient(grad_output, (len(self._input), self.bias.value.size))
        self.weight.grad[:] = self._input.T @ grad_output
        self.bias.grad[:] = grad_output.sum(axis=0)
        return grad_output @ self.weight.value.T

    def parameters(self):
        return self.weight, self.bias


class Tanh(Layer):
    def __init__(self):
        self._output = None

    def forward(self, x):
        self._output = np.tanh(x)
        return self._output

    def backward(self, grad_output):
        if self._output is None:
            raise RuntimeError("Перед backward вызовите forward")
        grad_output = _check_gradient(grad_output, self._output.shape)
        return grad_output * (1 - self._output**2)


class Sigmoid(Layer):
    def __init__(self):
        self._output = None

    def forward(self, x):
        x = np.asarray(x, dtype=float)
        # В обеих ветвях показатель экспоненты неположительный.
        exp_term = np.exp(-np.abs(x))
        self._output = np.where(x >= 0, 1 / (1 + exp_term), exp_term / (1 + exp_term))
        return self._output

    def backward(self, grad_output):
        if self._output is None:
            raise RuntimeError("Перед backward вызовите forward")
        grad_output = _check_gradient(grad_output, self._output.shape)
        return grad_output * self._output * (1 - self._output)

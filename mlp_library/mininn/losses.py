import numpy as np


class MSELoss:
    """Средний квадрат ошибки по всем объектам и всем выходам сети."""

    def __init__(self):
        self._error = None

    def forward(self, prediction, target):
        prediction = np.asarray(prediction, dtype=float)
        target = np.asarray(target, dtype=float)
        if prediction.shape != target.shape or prediction.size == 0:
            raise ValueError("Предсказания и ответы должны иметь одинаковую непустую форму")
        self._error = prediction - target
        return float(np.mean(self._error**2))

    def backward(self):
        if self._error is None:
            raise RuntimeError("Сначала вычислите значение MSE через forward")
        return 2 * self._error / self._error.size

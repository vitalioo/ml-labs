from math import isfinite


class SGD:
    """Шаг градиентного спуска по градиентам последнего обратного прохода."""

    def __init__(self, parameters, lr):
        if not isfinite(lr) or lr <= 0:
            raise ValueError("Скорость обучения должна быть конечной и положительной")
        self.parameters = tuple(parameters)
        self.lr = lr

    def step(self):
        for parameter in self.parameters:
            parameter.value -= self.lr * parameter.grad

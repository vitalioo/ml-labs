class Sequential:
    """Цепочка слоёв в порядке от входа к выходу."""

    def __init__(self, *layers):
        if not layers:
            raise ValueError("Добавьте хотя бы один слой")
        if len({id(layer) for layer in layers}) != len(layers):
            raise ValueError("Для каждой позиции создайте отдельный экземпляр слоя")
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad_output):
        for layer in reversed(self.layers):
            grad_output = layer.backward(grad_output)
        return grad_output

    def parameters(self):
        for layer in self.layers:
            yield from layer.parameters()

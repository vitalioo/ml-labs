import unittest

import numpy as np

from mininn import Activation, Linear, MSELoss, SGD, Sequential, Sigmoid, Tanh


def central_difference(values, evaluate, h=1e-6):
    gradient = np.empty_like(values)
    for index in np.ndindex(values.shape):
        original = values[index]
        values[index] = original + h
        plus = evaluate()
        values[index] = original - h
        minus = evaluate()
        values[index] = original
        gradient[index] = (plus - minus) / (2 * h)
    return gradient


class TestMiniNN(unittest.TestCase):
    def test_gradients(self):
        def relu():
            return Activation(lambda x: np.maximum(x, 0), lambda x: x > 0)

        for activation in (Tanh, Sigmoid, relu):
            with self.subTest(activation=activation.__name__):
                rng = np.random.default_rng(11)
                model = Sequential(
                    Linear(2, 3, rng=rng), activation(),
                    Linear(3, 2, rng=rng), activation(), Linear(2, 2, rng=rng),
                )
                x = rng.normal(size=(4, 2))
                target = rng.normal(size=(4, 2))
                loss = MSELoss()
                loss.forward(model.forward(x), target)
                grad_input = model.backward(loss.backward())

                def evaluate():
                    return np.mean((model.forward(x) - target) ** 2)

                np.testing.assert_allclose(grad_input, central_difference(x, evaluate), atol=1e-6, rtol=0)
                for parameter in model.parameters():
                    numeric = central_difference(parameter.value, evaluate)
                    np.testing.assert_allclose(parameter.grad, numeric, atol=1e-6, rtol=0)

    def test_custom_derivative_uses_input_and_incoming_gradient(self):
        square = Activation(np.square, lambda x: 2 * x)
        np.testing.assert_array_equal(square.forward([[-2., 3.]]), [[4., 9.]])
        np.testing.assert_array_equal(square.backward([[3., -1.]]), [[-12., -6.]])

    def test_mse(self):
        loss = MSELoss()
        self.assertEqual(loss.forward([[3, 0], [2, 1]], [[1, 2], [2, 1]]), 2.0)
        np.testing.assert_array_equal(loss.backward(), [[1, -1], [0, 0]])
        with self.assertRaises(ValueError):
            loss.forward(np.ones((3, 1)), np.ones(3))

    def test_backward_overwrites_gradients_and_only_step_updates_weights(self):
        model = Sequential(Linear(2, 1, rng=np.random.default_rng(5)))
        params = list(model.parameters())
        before = [p.value.copy() for p in params]
        optimizer = SGD(model.parameters(), lr=0.1)
        x = np.array([[1., 2.], [3., 4.]])
        model.forward(x)
        model.backward([[2.], [3.]])
        model.backward([[1.], [1.]])

        for p, value in zip(params, before):
            np.testing.assert_array_equal(p.value, value)
        np.testing.assert_array_equal(params[0].grad, [[4.], [6.]])
        np.testing.assert_array_equal(params[1].grad, [2.])
        optimizer.step()
        for p, value in zip(params, before):
            np.testing.assert_allclose(p.value, value - 0.1 * p.grad)

    def test_sigmoid_as_output_activation(self):
        model = Sequential(Linear(1, 1, rng=np.random.default_rng(1)), Sigmoid())
        predictions = model.forward([[-1.], [0.], [1.]])
        self.assertTrue(np.all((predictions > 0) & (predictions < 1)))
        with np.errstate(over="raise"):
            np.testing.assert_array_equal(Sigmoid().forward([[-1000., 0., 1000.]]), [[0., 0.5, 1.]])

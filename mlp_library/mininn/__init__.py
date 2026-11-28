"""Учебная библиотека многослойного перцептрона на NumPy."""

from .layers import Activation, Linear, Sigmoid, Tanh
from .losses import MSELoss
from .model import Sequential
from .optim import SGD

__all__ = ["Activation", "Linear", "MSELoss", "SGD", "Sequential", "Sigmoid", "Tanh"]

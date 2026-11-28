"""Учебная библиотека многослойного перцептрона на NumPy."""

from .layers import Linear, Sigmoid, Tanh
from .losses import MSELoss
from .model import Sequential
from .optim import SGD

__all__ = ["Linear", "MSELoss", "SGD", "Sequential", "Sigmoid", "Tanh"]

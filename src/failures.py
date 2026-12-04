"""
Test functions for optimization failure modes.

Includes:
- f_local: 1D function with two local minima (W-shape)
- f_saddle: 2D saddle point function
- f_plateau: 1D function with flat regions (vanishing gradient)
- f_rosenbrock: 2D ill-conditioned narrow valley (banana function)
"""

import numpy as np


def f_local(x):
    """1D W-shaped function with two local minima."""
    return x**4 - 4 * x**3 + 4 * x**2


def grad_f_local(x, h=1e-5):
    """Numerical gradient of f_local."""
    from src.derivatives import numerical_derivative_1d
    return numerical_derivative_1d(f_local, x, h)


def f_saddle(x, y):
    """2D saddle function: f(x, y) = x^2 - y^2."""
    return x**2 - y**2


def grad_f_saddle(x, y, h=1e-5):
    """Analytical gradient of f_saddle."""
    return np.array([2 * x, -2 * y])


def f_plateau(x):
    """1D sigmoid-like function with flat plateaus."""
    return 1 / (1 + np.exp(-10 * (x - 1.5)))


def grad_f_plateau(x, h=1e-5):
    """Numerical gradient of f_plateau."""
    from src.derivatives import numerical_derivative_1d
    return numerical_derivative_1d(f_plateau, x, h)


def f_rosenbrock(x, y, a=1.0, b=100.0):
    """2D Rosenbrock function (narrow banana valley)."""
    return (a - x)**2 + b * (y - x**2)**2


def grad_f_rosenbrock(x, y, a=1.0, b=100.0):
    """Analytical gradient of f_rosenbrock."""
    df_dx = -2 * (a - x) - 4 * b * x * (y - x**2)
    df_dy = 2 * b * (y - x**2)
    return np.array([df_dx, df_dy])

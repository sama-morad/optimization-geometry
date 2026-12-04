"""
Numerical differentiation utilities.

Implements central-difference approximations for derivatives in 1D and 2D.
No autograd—every derivative is written from scratch.
"""

import numpy as np


def numerical_derivative_1d(f, x, h=1e-5):
    """
    Approximate f'(x) using the central difference formula.

    f'(x) ≈ (f(x + h) - f(x - h)) / (2h)

    Parameters
    ----------
    f : callable
        A function of one variable.
    x : float
        Point at which to evaluate the derivative.
    h : float
        Step size for the finite difference.

    Returns
    -------
    float
        Approximation of f'(x).
    """
    return (f(x + h) - f(x - h)) / (2 * h)


def partial_x(f, x, y, h=1e-5):
    """
    Approximate ∂f/∂x at (x, y) using central differences, holding y fixed.
    """
    return (f(x + h, y) - f(x - h, y)) / (2 * h)


def partial_y(f, x, y, h=1e-5):
    """
    Approximate ∂f/∂y at (x, y) using central differences, holding x fixed.
    """
    return (f(x, y + h) - f(x, y - h)) / (2 * h)


def gradient_2d(f, x, y, h=1e-5):
    """
    Approximate the gradient vector ∇f(x, y) = (∂f/∂x, ∂f/∂y).
    """
    return np.array([partial_x(f, x, y, h), partial_y(f, x, y, h)])

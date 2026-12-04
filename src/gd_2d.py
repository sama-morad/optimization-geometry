"""
Two-dimensional gradient descent.

Implements the update rule:
    x_{n+1} = x_n - eta * ∇f(x_n)
"""

import numpy as np
from src.derivatives import gradient_2d


def gradient_descent_2d(f, grad, x_start, eta, n_steps):
    """
    Run gradient descent on a 2D function.

    Parameters
    ----------
    f : callable
        Objective function f(x, y).
    grad : callable
        Gradient function returning np.array([df_dx, df_dy]).
    x_start : list or tuple
        Starting point [x0, y0].
    eta : float
        Learning rate.
    n_steps : int
        Number of iterations.

    Returns
    -------
    trajectory : np.ndarray
        Array of shape (n_steps + 1, 2).
    """
    trajectory = [np.array(x_start, dtype=float)]
    x = np.array(x_start, dtype=float)
    for _ in range(n_steps):
        g = grad(x[0], x[1])
        x = x - eta * g
        trajectory.append(x.copy())
    return np.array(trajectory)

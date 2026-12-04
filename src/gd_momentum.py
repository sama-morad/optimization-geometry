"""
Momentum (Heavy-Ball) gradient descent in 2D.

Implements:
    v_{n+1} = gamma * v_n - eta * grad(f)(x_n)
    x_{n+1} = x_n + v_{n+1}
"""

import numpy as np
from src.derivatives import gradient_2d


def gradient_descent_momentum_2d(f, grad, x_start, eta, gamma, n_steps):
    """
    Run gradient descent with momentum.

    Parameters
    ----------
    f : callable
        Objective function f(x, y).
    grad : callable
        Gradient function.
    x_start : list or tuple
        Starting point [x0, y0].
    eta : float
        Learning rate.
    gamma : float
        Momentum coefficient (typically 0.9).
    n_steps : int
        Number of iterations.

    Returns
    -------
    trajectory : np.ndarray
        Array of shape (n_steps + 1, 2).
    """
    trajectory = [np.array(x_start, dtype=float)]
    x = np.array(x_start, dtype=float)
    v = np.zeros(2)
    for _ in range(n_steps):
        g = grad(x[0], x[1])
        v = gamma * v - eta * g
        x = x + v
        trajectory.append(x.copy())
    return np.array(trajectory)

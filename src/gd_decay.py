"""
Gradient descent with learning-rate decay.

Implements:
    eta_t = eta_0 / (1 + decay * t)
    x_{n+1} = x_n - eta_t * grad(f)(x_n)
"""

import numpy as np
from src.derivatives import gradient_2d


def gradient_descent_decay_2d(f, grad, x_start, eta_0, decay, n_steps):
    """
    Run gradient descent with decaying learning rate.

    Parameters
    ----------
    f : callable
        Objective function f(x, y).
    grad : callable
        Gradient function.
    x_start : list or tuple
        Starting point [x0, y0].
    eta_0 : float
        Initial learning rate.
    decay : float
        Decay coefficient.
    n_steps : int
        Number of iterations.

    Returns
    -------
    trajectory : np.ndarray
        Array of shape (n_steps + 1, 2).
    """
    trajectory = [np.array(x_start, dtype=float)]
    x = np.array(x_start, dtype=float)
    for t in range(n_steps):
        eta_t = eta_0 / (1 + decay * t)
        g = grad(x[0], x[1])
        x = x - eta_t * g
        trajectory.append(x.copy())
    return np.array(trajectory)


def gradient_descent_momentum_decay_2d(f, grad, x_start, eta_0, gamma, decay, n_steps):
    """
    Run gradient descent with both momentum and learning-rate decay.

    Parameters
    ----------
    f : callable
        Objective function f(x, y).
    grad : callable
        Gradient function.
    x_start : list or tuple
        Starting point [x0, y0].
    eta_0 : float
        Initial learning rate.
    gamma : float
        Momentum coefficient.
    decay : float
        Decay coefficient.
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
    for t in range(n_steps):
        eta_t = eta_0 / (1 + decay * t)
        g = grad(x[0], x[1])
        v = gamma * v - eta_t * g
        x = x + v
        trajectory.append(x.copy())
    return np.array(trajectory)

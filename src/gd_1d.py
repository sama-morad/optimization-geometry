"""
One-dimensional gradient descent.

Implements the update rule:
    x_{n+1} = x_n - eta * f'(x_n)
"""

from src.derivatives import numerical_derivative_1d


def gradient_descent_1d(f, x_start, eta, n_steps, h=1e-5):
    """
    Run gradient descent on a 1D function.

    Parameters
    ----------
    f : callable
        Objective function f(x).
    x_start : float
        Starting point.
    eta : float
        Learning rate (step size).
    n_steps : int
        Number of iterations.
    h : float
        Step size for numerical differentiation.

    Returns
    -------
    xs : list of float
        Trajectory of x values, including the starting point.
    """
    xs = [x_start]
    x = x_start
    for _ in range(n_steps):
        grad = numerical_derivative_1d(f, x, h)
        x = x - eta * grad
        xs.append(x)
    return xs

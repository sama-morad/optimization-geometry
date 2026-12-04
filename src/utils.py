"""
Plotting utilities for optimization landscapes.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_1d_landscape(f, trajectory, title="1D Landscape", xlim=(-1, 4), ylim=None):
    """Plot a 1D landscape with a gradient descent trajectory."""
    x_vals = np.linspace(xlim[0], xlim[1], 400)
    plt.figure(figsize=(8, 5))
    plt.plot(x_vals, f(x_vals), linewidth=2, label='Landscape')
    if trajectory is not None:
        traj = np.array(trajectory)
        plt.plot(traj, f(traj), 'ro-', markersize=4, label='GD path')
        plt.plot(traj[-1], f(traj[-1]), 'g*', markersize=12, label='End')
    plt.title(title)
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    if ylim:
        plt.ylim(ylim)
    plt.show()


def plot_2d_contours(f, x_range, y_range, trajectory=None, title="2D Landscape", levels=20, cmap='viridis'):
    """Plot a 2D contour map with an optional trajectory."""
    x = np.linspace(x_range[0], x_range[1], 200)
    y = np.linspace(y_range[0], y_range[1], 200)
    X, Y = np.meshgrid(x, y)
    Z = f(X, Y)

    plt.figure(figsize=(6, 6))
    contour = plt.contour(X, Y, Z, levels=levels, cmap=cmap)
    plt.colorbar(contour, label='f(x, y)')
    if trajectory is not None:
        traj = np.array(trajectory)
        plt.plot(traj[:, 0], traj[:, 1], 'ro-', markersize=3, label='GD path', alpha=0.7)
    plt.title(title)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    return X, Y, Z

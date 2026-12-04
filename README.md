# Project 1: Geometry of Optimization Failure

## The Question
Why does gradient descent—the engine of modern artificial intelligence—sometimes fail to find the best solution?

I built a from-scratch exploration of optimization landscapes in one and two dimensions using only NumPy and Matplotlib. No PyTorch. No TensorFlow. No autograd. I wrote every derivative, every update rule, and every plot myself.

## What I Built

| Component | What It Does |
|-----------|-------------|
| Numerical derivatives | Central-difference approximations of slopes in 1D and 2D |
| Gradient descent | The classic update rule $x_{n+1} = x_n - \eta \nabla f(x_n)$ |
| Momentum | Heavy-ball velocity that remembers previous direction |
| Learning-rate decay | Step size that shrinks over time for precision near the bottom |
| Failure-mode cases | Local minima, saddle points, plateaus, and the Rosenbrock valley |

## Key Findings

1. **Starting point determines destiny.** On a landscape with multiple valleys, gradient descent settles where it starts, not where it should end.
2. **Saddles and plateaus stall progress.** When the gradient vanishes, the optimizer stops—even when the true bottom is nearby.
3. **Ill-conditioning causes zigzagging.** The Rosenbrock function exposes how narrow valleys defeat naive gradient descent.
4. **Momentum and decay help, but do not cure.** They smooth the path and permit settling, yet no fixed schedule guarantees success on unknown landscapes.

## Connection to My Studies

This project closes the visible Calculus, Ordinary Differential Equations, and Numerical Analysis gaps in my undergraduate transcript. It is directly relevant to the MATHS-DISC Scientific Machine Learning track, where numerical stability and optimization geometry are foundational.

## How to Run

```bash
pip install -r requirements.txt
python -m src.gd_2d
```

Open `notebooks/project1_workshop.ipynb` for the full narrative with figures.

## Author
Sama Hussien Mohammed — BSc in Applied Statistics, graduating Spring 2027.

"""Exact lower bounds at kappa = 7: the quadratic f(x) = (x1^2 + 7 x2^2) / 2.

With x0 = (1, 1/5), c = 1/4 and steps 1, 1/2, 1/4, ... exact arithmetic
verifies that:
- restarting rejects 1 and 1/2 and accepts 1/4 (strict rejections);
- memory, after the first iteration, tries 1/2, rejects it and accepts 1/4;
- x1 = (3/4) R x0 with R = diag(1, -1), so f(x1) = (9/16) f(x0).
Since R is an isometry that leaves f invariant and the Armijo tests are
homogeneous, the same iteration repeats identically at every step, scaled by 3/4.
"""
from fractions import Fraction as Fr

C = Fr(1, 4)


def f(x):
    return (x[0] ** 2 + 7 * x[1] ** 2) / 2


def grad(x):
    return (x[0], 7 * x[1])


def outcome(x, t):
    """Armijo residual f(x - t g) - f(x) + c t |g|^2: <= 0 accepts, > 0 rejects."""
    g = grad(x)
    y = (x[0] - t * g[0], x[1] - t * g[1])
    return f(y) - f(x) + C * t * (g[0] ** 2 + g[1] ** 2)


def main():
    x0 = (Fr(1), Fr(1, 5))
    residuals = {t: outcome(x0, t) for t in (Fr(1), Fr(1, 2), Fr(1, 4))}
    for t, r in residuals.items():
        print(f"step {t}: Armijo residual {r} ({'rejected' if r > 0 else 'accepted'})")
    assert residuals[Fr(1)] > 0 and residuals[Fr(1, 2)] > 0 and residuals[Fr(1, 4)] <= 0
    g = grad(x0)
    x1 = (x0[0] - g[0] / 4, x0[1] - g[1] / 4)
    assert x1 == (Fr(3, 4) * x0[0], -Fr(3, 4) * x0[1]), x1
    assert f(x1) == Fr(9, 16) * f(x0)
    # invariance: f(R x) = f(x) and residuals homogeneous of degree 2 in x
    for t in (Fr(1), Fr(1, 2), Fr(1, 4)):
        assert outcome(x1, t) == Fr(9, 16) * outcome(x0, t)
    print(f"x1 = {x1} = (3/4) diag(1, -1) x0, f(x1) / f(x0) = {f(x1) / f(x0)}")
    print("At every iteration: restarting makes 0R 1R 2A (3 evaluations of f),")
    print("memory, from the second iteration on, makes 1R 2A (2 evaluations); f decreases by a factor 9/16.")


if __name__ == "__main__":
    main()

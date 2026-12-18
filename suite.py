# CS164 Final Project - a small suite of optimization algorithms not covered in class
# Algorithms (all written from scratch with numpy):
#   1. Nelder-Mead simplex      (derivative-free)        Kochenderfer & Wheeler 7.5
#   2. BFGS quasi-Newton        (gradient only)          Kochenderfer & Wheeler 6.3
#   3. Adam                     (adaptive gradient)      Kochenderfer & Wheeler 5.8
#   4. Augmented Lagrangian     (CONSTRAINED, g(x)<=0)   Kochenderfer & Wheeler 10.8, Nocedal & Wright ch. 17
# SciPy is used ONLY to double-check answers, never to produce them.

import numpy as np


# ---------------------------------------------------------------- test functions
def rosenbrock(x, a=1.0, b=100.0):
    x = np.asarray(x, float)
    return np.sum(b * (x[1:] - x[:-1] ** 2) ** 2 + (a - x[:-1]) ** 2)


def rosenbrock_grad(x, a=1.0, b=100.0):
    x = np.asarray(x, float)
    g = np.zeros_like(x)
    g[:-1] += -4 * b * x[:-1] * (x[1:] - x[:-1] ** 2) - 2 * (a - x[:-1])
    g[1:] += 2 * b * (x[1:] - x[:-1] ** 2)
    return g


def booth(x):
    return (x[0] + 2 * x[1] - 7) ** 2 + (2 * x[0] + x[1] - 5) ** 2


def booth_grad(x):
    u, v = x[0] + 2 * x[1] - 7, 2 * x[0] + x[1] - 5
    return np.array([2 * u + 4 * v, 4 * u + 2 * v])


def himmelblau(x):
    return (x[0] ** 2 + x[1] - 11) ** 2 + (x[0] + x[1] ** 2 - 7) ** 2


def himmelblau_grad(x):
    u, v = x[0] ** 2 + x[1] - 11, x[0] + x[1] ** 2 - 7
    return np.array([4 * x[0] * u + 2 * v, 2 * u + 4 * x[1] * v])


HIMMELBLAU_MINS = np.array([[3.0, 2.0], [-2.805118, 3.131312],
                            [-3.779310, -3.283186], [3.584428, -1.848126]])


# ---------------------------------------------------------------- call counter
class Counted:
    """Wraps f and grad so every algorithm is charged for each call it makes."""

    def __init__(self, f, grad=None):
        self._f, self._g = f, grad
        self.nf = self.ng = 0

    def f(self, x):
        self.nf += 1
        return self._f(x)

    def grad(self, x):
        self.ng += 1
        return self._g(x)

    @property
    def evals(self):
        return self.nf + self.ng


# ---------------------------------------------------------------- 1. Nelder-Mead
def nelder_mead(f, x0, step=0.5, tol=1e-12, max_evals=20000,
                alpha=1.0, beta=2.0, gamma=0.5, delta=0.5, counter=None):
    """Reflect / expand / contract / shrink a simplex of n+1 points. No gradients."""
    x0 = np.asarray(x0, float)
    n = len(x0)
    S = [x0] + [x0 + step * np.eye(n)[i] for i in range(n)]
    S = np.array(S)
    y = np.array([f(p) for p in S])
    path = [S[np.argmin(y)].copy()]
    while True:
        order = np.argsort(y)
        S, y = S[order], y[order]
        path.append(S[0].copy())
        if np.std(y) < tol or (counter and counter.evals >= max_evals):
            break
        xm = S[:-1].mean(axis=0)                      # centroid without the worst
        xr = xm + alpha * (xm - S[-1]); yr = f(xr)    # reflection
        if yr < y[0]:
            xe = xm + beta * (xr - xm); ye = f(xe)    # expansion
            S[-1], y[-1] = (xe, ye) if ye < yr else (xr, yr)
        elif yr < y[-2]:
            S[-1], y[-1] = xr, yr
        else:
            if yr < y[-1]:
                S[-1], y[-1] = xr, yr
            xc = xm + gamma * (S[-1] - xm); yc = f(xc)  # contraction
            if yc < y[-1]:
                S[-1], y[-1] = xc, yc
            else:                                       # shrink toward the best
                for i in range(1, n + 1):
                    S[i] = S[0] + delta * (S[i] - S[0])
                    y[i] = f(S[i])
    return S[0], np.array(path)


# ---------------------------------------------------------------- 2. BFGS
def backtracking(f, x, fx, g, d, alpha=1.0, p=0.5, c=1e-4):
    while f(x + alpha * d) > fx + c * alpha * g @ d:
        alpha *= p
        if alpha < 1e-16:
            break
    return alpha


def bfgs(f, grad, x0, tol=1e-6, max_iter=5000):
    """Quasi-Newton: build an inverse-Hessian estimate Q from gradient changes.
    Q stays positive definite as long as y.s > 0, so d = -Q g is always a descent
    direction (no Hessian, no matrix inverse, no saddle trap)."""
    x = np.asarray(x0, float)
    n = len(x)
    Q = np.eye(n)
    g = grad(x); fx = f(x)
    path = [x.copy()]
    for _ in range(max_iter):
        if np.linalg.norm(g) < tol:
            break
        d = -Q @ g
        a = backtracking(f, x, fx, g, d)
        x_new = x + a * d
        g_new = grad(x_new)
        s, y = x_new - x, g_new - g
        ys = y @ s
        if ys > 1e-12:                                  # curvature condition
            rho = 1.0 / ys
            I = np.eye(n)
            Q = (I - rho * np.outer(s, y)) @ Q @ (I - rho * np.outer(y, s)) + rho * np.outer(s, s)
        x, g = x_new, g_new
        fx = f(x)
        path.append(x.copy())
        if np.linalg.norm(s) < 1e-12 * (1 + np.linalg.norm(x)):   # stalled at machine precision
            break
    return x, np.array(path)


# ---------------------------------------------------------------- 3. Adam
def adam(grad, x0, alpha=0.01, b1=0.9, b2=0.999, eps=1e-8, tol=1e-6, max_iter=20000):
    """Momentum (first moment v) + per-coordinate step scaling (second moment s)."""
    x = np.asarray(x0, float)
    v = np.zeros_like(x); s = np.zeros_like(x)
    path = [x.copy()]
    for k in range(1, max_iter + 1):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            break
        v = b1 * v + (1 - b1) * g
        s = b2 * s + (1 - b2) * g * g
        vh, sh = v / (1 - b1 ** k), s / (1 - b2 ** k)   # bias correction
        x = x - alpha * vh / (np.sqrt(sh) + eps)
        path.append(x.copy())
    return x, np.array(path)


# ---------------------------------------------------------------- 4. Augmented Lagrangian
def augmented_lagrangian(f, grad, g, g_grad, x0, rho=10.0, growth=2.0, mu=0.0,
                         tol=1e-8, max_outer=50):
    """min f(x) s.t. g(x) <= 0. Inner problem solved with our own BFGS.
    L_A(x) = f(x) + (max(0, mu + rho g)^2 - mu^2) / (2 rho)
    After each inner solve: mu <- max(0, mu + rho g(x)); rho <- growth * rho only if the
    constraint is still violated and the violation did not shrink to a quarter (cap 1e6)."""
    x = np.asarray(x0, float)
    hist = []
    prev_viol = np.inf
    for k in range(max_outer):
        def LA(z, mu=mu, rho=rho):
            return f(z) + (max(0.0, mu + rho * g(z)) ** 2 - mu ** 2) / (2 * rho)

        def LA_grad(z, mu=mu, rho=rho):
            return grad(z) + max(0.0, mu + rho * g(z)) * g_grad(z)

        x, _ = bfgs(LA, LA_grad, x, tol=1e-9)
        mu_new = max(0.0, mu + rho * g(x))
        viol = max(0.0, g(x))
        hist.append((k + 1, x.copy(), mu_new, rho, viol))
        if viol < tol and abs(mu_new - mu) < tol:
            mu = mu_new
            break
        if viol > tol and viol > 0.25 * prev_viol:
            rho = min(rho * growth, 1e6)
        mu, prev_viol = mu_new, viol
    return x, mu, hist

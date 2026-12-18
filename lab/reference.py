"""Independent scalar objectives and NumPy optimizer updates."""
import numpy as np


def objective(scene, p):
    x, y = p
    if scene == 0:
        r = np.array([x**2 + y - 11, x + y**2 - 7])
        J = np.array([[2*x, 1], [1, 2*y]])
        return r @ r, 2 * J.T @ r
    if scene == 1:
        r = np.array([1-x, 10*(y-x**2)])
        J = np.array([[-1, 0], [-20*x, 10]])
        return r @ r, 2 * J.T @ r
    if scene == 2:
        g = np.diag([1, 16]) @ p
        return p @ g / 2, g
    a, b = max(x-1, 0), max(x-2, 0)
    return 12.5*x*x-12*(a*a-b*b), np.array([25*x-24*(a-b), 0.])


def solve(scene, method, start, alpha, beta, steps=240):
    x = np.array(start, dtype=float)
    old = x.copy()
    m = v = 0.
    for k in range(steps+1):
        loss, g = objective(scene, x)
        if loss > 1e12:
            break
        yield [*x, loss]
        if method in (1, 2):
            z = x + beta*(x-old)
            if method == 2:
                _, g = objective(scene, z)
            old, x = x, z-alpha*g
        elif method == 3:
            m = .9*m + .1*g
            v = .999*v + .001*g**2
            x -= alpha*(m/(1-.9**(k+1)))/(np.sqrt(v/(1-.999**(k+1)))+1e-8)
        elif method == 4:
            v += g**2
            x -= alpha*g/(np.sqrt(v)+1e-8)
        else:
            x -= alpha*g

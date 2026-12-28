"""Contest-27B: changes between checkpoints, how much of every step stands in them, and the direction of the input side, learned across the
outputs (fold by fold). Everything in whitened outputs. A module."""

from rules import *
from prep import whitener  # noqa: F401  (engine.py takes it from here)

B1 = 0.9


def step_weights(grid, size, b1=B1, b2=0.999):
    """W [stretches, steps]: how much the gradient of step s counts in the change between two saves of the grid (one Adam from step 1
    on; size = relative size of every step's gradient)"""
    S = grid[-1]
    W = np.zeros((len(grid) - 1, S))
    v = 0.0
    for j in range(1, S + 1):
        v = b2 * v + (1 - b2) * size[j - 1] ** 2
        n = np.searchsorted(grid, j) - 1
        if n < 0:
            continue
        s = np.arange(j)
        W[n, s] += (1 - b1) * b1 ** (j - 1 - s) / (1 - b1**j) / (np.sqrt(v / (1 - b2**j)) + 1e-12)
    return W


def cut(W, grid):
    """older momentum out: change n - rho_n x change n-1 holds nothing from before stretch n-1"""
    U, rho = W.copy(), np.zeros(len(W))
    for n in range(1, len(W)):
        if grid[n - 1] > 0:
            q = grid[n - 1] - 1
            rho[n] = W[n, q] / W[n - 1, q]
            U[n] = W[n] - rho[n] * W[n - 1]
            U[n, : grid[n - 1]] = 0
    return rho, U


class Saves:
    """whitened B of every save, [5120, columns], in learning rates"""

    def __init__(s, run, W):
        s.run, s.W, s.kept = run, W, {}

    def __getitem__(s, k):
        if k not in s.kept:
            b = torch.from_numpy(lab4.B(s.run, k).copy()) / 4e-5
            s.kept[k] = s.W.T @ b.permute(1, 0, 2).reshape(5120, -1)
        return s.kept[k]

    def stretches(s, grid, size, b2=0.999, nocut=False):
        """X: list of changes with the older momentum taken out; U [stretches, steps]"""
        W = step_weights(grid, size, b2=b2)
        rho, U = cut(W, grid)
        if nocut:
            rho, U = 0 * rho, W
        X, old = [], None
        for n in range(len(grid) - 1):
            d = s[grid[n + 1]] - s[grid[n]]
            X.append(d - float(rho[n]) * old if rho[n] else d)
            old = d
        return X, U


HF = 8
FOLD = torch.from_numpy(np.random.default_rng(7).permutation(np.arange(5120) % HF))
IDX = [torch.nonzero(FOLD == h)[:, 0] for h in range(HF)]


def mats(X, R, xs=None):
    """per fold: M [H, columns, regressors] = X'R and N [H, columns, columns] = X'X of one stretch, X at length 1"""
    X = X / (xs or float(X.norm()))
    M = torch.stack([X[i].T @ R[:, i].T for i in IDX])
    N = torch.stack([X[i].T @ X[i] for i in IDX])
    return M, N


def solve(m, N, rr):
    N = N / N.diagonal().mean()
    w = torch.linalg.solve((N + rr * torch.eye(len(N))).double(), m.double())
    return (w / w.norm()).float()

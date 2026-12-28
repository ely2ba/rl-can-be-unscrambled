"""Contest-27B: which steps stand with which weight in the change between two checkpoints (Adam). A module."""

import json, os, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import contest_log

torch.set_num_threads(1)
torch.set_grad_enabled(False)


def gradient_sizes(run):
    g = json.load(open(contest_log.HERE + "curves.json"))[run]["actor/grad_norm"]
    return np.array([g[str(s)] for s in range(1, max(map(int, g)) + 1)])


def weights(saves, sizes, b1=0.9, b2=0.999):
    """saves: [0, 5, 10, ...]. -> W [windows, steps]; column s-1 is step s"""
    v, S = 0.0, saves[-1]
    W = np.zeros((len(saves) - 1, S))
    for j in range(1, S + 1):
        v = b2 * v + (1 - b2) * sizes[j - 1] ** 2
        n = np.searchsorted(saves, j) - 1
        s = np.arange(j)
        W[n, s] += (1 - b1) * b1 ** (j - 1 - s) / (1 - b1**j) / (np.sqrt(v / (1 - b2**j)) + 1e-9)
    return W


def cut(W, saves):
    U, rho = W.copy(), np.zeros(len(W))
    for n in range(1, len(W)):
        if saves[n - 1] > 0:
            q = saves[n - 1] - 1
            rho[n] = W[n, q] / W[n - 1, q]
            U[n] = W[n] - rho[n] * W[n - 1]
            U[n, : saves[n - 1]] = 0
    return rho, U


def ready(run):
    """saves whose steps are all here"""
    have = set(contest_log.steps(run))
    return [s for s in contest_log.saves(run) if all(k in have for k in range(1, s + 1))]


def windows(run):
    """yields n, (first step, last step), X_n [matrices, 5120, 32] torch float32 (not normalised), U[n] [steps]"""
    sv = [0] + ready(run)
    W = weights(sv, gradient_sizes(run))
    rho, U = cut(W, sv)
    prev, old = torch.from_numpy(contest_log.B(run, 0).copy()), None
    for n in range(len(sv) - 1):
        b = torch.from_numpy(contest_log.B(run, sv[n + 1]).copy())
        d = b - prev
        prev = b
        yield n, (sv[n] + 1, sv[n + 1]), d - float(rho[n]) * old if n else d, U[n]
        old = d


class Filter:
    """(C + eps)^-1 x eps, C = mean of v v'/|v|^2 over (centred) answers: takes down what all answers push alike. Applied once to rows = the group's Quieter applied to both sides"""

    def __init__(self, v, many=2500):
        y = v[torch.randperm(len(v), generator=torch.manual_seed(0))[:many]]
        y = y / y.norm(dim=1, keepdim=True).clamp_min(1e-9)
        lam, u = torch.linalg.eigh((y @ y.T / len(y)).double())
        ok = lam > 1e-9
        lam, u = lam[ok].float(), u[:, ok].float()
        self.e = (y.T @ u) / (lam * len(y)).sqrt()
        eps = 1 / v.shape[1]
        self.down = 1 - eps / (lam + eps)

    def __call__(self, v):
        return v - (v @ self.e) * self.down @ self.e.T


def centred(v):
    x = v.reshape(-1, 8, v.shape[-1])
    return (x - x.mean(1, keepdim=True)).reshape(-1, v.shape[-1])  # the 8 answers to a question stand together in every file


def shuffled(scores, rng):
    return np.stack([x.reshape(32, 8)[np.arange(32)[:, None], np.argsort(rng.random((32, 8)), 1)].ravel() for x in scores])


def adv(s):
    x = s.reshape(len(s), 32, 8)
    d = x.std(2, ddof=1, keepdims=True)
    return np.where(d > 0, (x - x.mean(2, keepdims=True)) / np.maximum(d, 1e-9), 0).reshape(len(s), 256)


def check(run, many=100, show=True):
    """for every window: (true, shuffled [many]) share of the change that lies along the predicted direction, summed over the matrices"""
    last = ready(run)[-1]
    Z = [contest_log.log(run, s) for s in range(1, last + 1)]
    V = centred(torch.from_numpy(np.concatenate([contest_log.prints(z) for z in Z])))
    T = np.array([z["n"].sum() for z in Z], float)
    sc = np.stack([z["score"] for z in Z]).astype(float)
    F = Filter(V)
    rng = np.random.default_rng(0)
    pays = [adv(sc)] + [adv(shuffled(sc, rng)) for _ in range(many)]
    out = []
    for n, w, X, u in windows(run):
        X = X / X.flatten(1).norm(dim=1)[:, None, None]
        k = np.zeros(last)
        k[: len(u)] = u
        Q = torch.stack([torch.from_numpy(((k / T)[:, None] * a).ravel().astype(np.float32)) @ V for a in pays])
        Q = Q / Q.norm(dim=1, keepdim=True).clamp_min(1e-12)
        QF = F(Q)
        s = (torch.einsum("pd,mdr->pmr", QF, X) ** 2).sum((1, 2)) / (QF * Q).sum(1)
        s = s.numpy()
        out.append((w, s[0], s[1:]))
        if show:
            print(
                f"{run} steps {w[0]}-{w[1]}: true {s[0]:.4f} shuffled {s[1:].mean():.4f} largest {s[1:].max():.4f} z {(s[0] - s[1:].mean()) / s[1:].std():+.1f}, above {(s[0] > s[1:]).mean():.2f}",
                flush=True,
            )
    return out


if __name__ == "__main__":
    for r in sys.argv[1:]:
        check(r)

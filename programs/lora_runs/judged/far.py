"""From changes between checkpoints to small matrices. A module.

Only the sum of the changes of a stretch of steps is ever used. Output side: row scaling; the 1,200 main directions in which responses
to one prompt differ (texts only) are taken down by 1 / sqrt(1 + size / floor); then rotated (signs, Walsh-Hadamard, shuffled places)
and cut into eighths, so that a response is read on numbers from which the input side was not learned."""

import time

from common import *

FOLDS, B = 8, OUT // 8


def turn(x):
    """rotate in place, little memory"""
    x *= SIGN[:, None]
    h = 1
    while h < OUT:
        y = x.view(OUT // (2 * h), 2, h, -1)
        a = y[:, 0].clone()
        y[:, 0] += y[:, 1]
        torch.sub(a, y[:, 1], out=y[:, 1])
        h *= 2
    x /= OUT**0.5
    return x[PLACE]


class Far:
    def __init__(self, run, floor=0.3, kinds=(0, 1, 2), last=52):
        self.run, self.kinds = run, kinds
        z = np.load(f"{HOME}/out/ansdir_{run}.npz")
        self.Q = torch.from_numpy(z["Q"].astype(np.float32))
        self.low = torch.from_numpy((1 / np.sqrt(1 + z["e"] / floor) - 1).astype(np.float32))
        a = Answers(run, DATA)
        id = np.load(f"{HOME}/out/drawn_{run}.npy")
        rd = a.round[id]
        self.n = n = int((rd <= last).sum())
        self.round = rd[:n]
        del a
        V = np.load(f"{HOME}/out/V_{run}.npy", mmap_mode="r")
        W = np.load(f"{HOME}/out/partner_{run}.npz")["V"] if 2 in kinds else None
        self.U = []
        for k in kinds:
            x = torch.from_numpy((V[:n, k] if k < 2 else W[:n]).astype(np.float32)).T.contiguous()
            self.U.append(turn(self.bend(x)).T.contiguous())  # [answers, outputs]

    def bend(self, x):
        x += self.Q @ (self.low[:, None] * (self.Q.T @ x))
        return x

    def gram(self):
        U = torch.cat(self.U)
        return (U @ U.T).numpy()

    def change(self, rounds, signs=None):
        D = torch.zeros(OUT, RANK)
        for r in rounds:
            D.add_(load_change(self.run, r), alpha=1.0 if signs is None else float(signs[r]))
        g = float((D.double() ** 2).mean() ** 0.5)
        D /= g
        return turn(self.bend(D)), g

    def collect(self, stretches, signs=None, log=None):
        """marks [kinds x answers, eighths, columns], S, answers, stretch of every answer, rms"""
        idx = [np.flatnonzero(np.isin(self.round, s)) for s in stretches]
        at = np.cumsum([0] + [len(i) for i in idx])
        n = at[-1]
        K = len(self.kinds)
        H = torch.zeros(K, n, FOLDS, RANK)
        S = torch.zeros(RANK, RANK)
        rms = []
        t0 = time.time()
        for j, s in enumerate(stretches):
            D, g = self.change(s, signs)
            rms.append(g)
            S.addmm_(D.T, D)
            for k in range(K):
                u = self.U[k][idx[j]]
                for f in range(FOLDS):
                    H[k, at[j] : at[j + 1], f] = u[:, f * B : (f + 1) * B] @ D[f * B : (f + 1) * B]
            del D
            if log and (j % 10 == 9 or j == len(stretches) - 1):
                log(f"stretch {j + 1} of {len(stretches)}, {time.time() - t0:.0f} s")
        return H.view(K * n, FOLDS, RANK), S, np.concatenate(idx), np.repeat(np.arange(len(idx)), np.diff(at)), np.array(rms)


def solved(H, S, ridges, many, stretch, kinds):
    """-> {ridge: (T, P)}; P only inside a stretch (0 elsewhere). many = number of stretches"""
    ev, u = torch.linalg.eigh(S.double())
    ev = ev.clamp(min=0)
    u = u.float()
    m, F, c = H.shape
    h = (H.reshape(m * F, c) @ u).view(m, F, c)
    out = {}
    s = np.tile(stretch, kinds)
    same = s[:, None] == s[None]
    for r in ridges:
        A = h * (OUT * many / (ev + r * ev.mean())).sqrt().float()
        a = A.sum(1)
        T = (a.double() @ a.double().T).numpy()
        P = np.zeros((m, m))
        for f in range(F):
            P += (A[:, f] @ A[:, f].T).numpy()
        P[~same] = 0
        out[r] = T, P
    return out


def direction(H, S, pay, ridge):
    """input side learned from a pay on all marks (all eighths): to be used on OTHER changes"""
    C = S.double()
    C[range(RANK), range(RANK)] += ridge * C.trace() / RANK
    w = torch.linalg.solve(C, H.sum(1).double().T @ torch.from_numpy(pay))
    return (w / torch.sqrt(w @ (S.double() @ w))).numpy()


def grid(k, offset=0, first=1, last=43):
    """complete stretches of k rounds: saves at offset, offset + k, ..."""
    a = first + offset
    return [list(range(i, i + k)) for i in range(a, last + 2 - k, k)]

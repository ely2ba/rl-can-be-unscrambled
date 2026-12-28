"""Contest-27B: one run as arrays, 256 responses a step, the eight responses to a prompt together. A module.

Model: X_n (change of B between two checkpoints, older momentum taken out) = sum_s U[n,s]/T_s sum_i a_i v_i z_i' + noise."""

import os, sys

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
sys.dont_write_bytecode = True
import numpy as np, torch, time, json

torch.set_num_threads(1)
torch.set_grad_enabled(False)
import contest_log, contest_window

FL = {n: i for i, n in enumerate(contest_log.FLAGS)}
N13 = [
    "rl32n-base-s1",
    "rl32n-base-s2",
    "rl32n-base-s3",
    "rl32n-opd-anti-s1",
    "rl32n-opd-anti-s2",
    "rl32n-opd-anti-s3",
    "rl32n-opd-pro-s1",
    "rl32n-opd-pro-s2",
    "rl32n-sft-anti-s1",
    "rl32n-sft-anti-s2",
    "rl32n-sft-anti-s3",
    "rl32n-sft-pro-s1",
    "rl32n-sft-pro-s2",
]


def rss():
    return int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1e6


class Run:
    """last: use steps 1..last only. V is held as float32, [answers, 5120], in units of the usual size of every output"""

    def __init__(self, run, last=None, part="all", v=True):
        self.run = run
        self.last = last or contest_window.ready(run)[-1]
        Z = [contest_log.log(run, s) for s in range(1, self.last + 1)]
        self.V = None
        if v:
            self.V = torch.empty(len(Z) * 256, 5120)
            for i, z in enumerate(Z):
                self.V[i * 256 : (i + 1) * 256] = torch.from_numpy(contest_log.prints(z, part))
        c = lambda k: np.concatenate([z[k] for z in Z])
        self.score = c("score").astype(float)
        self.n = c("n").astype(float)
        self.think = c("think").astype(float)
        self.closed = c("closed")
        self.flags = c("flags")
        self.conf = c("conflicting")
        self.task = c("task")
        self.group = np.repeat(np.arange(len(self.score) // 8), 8)
        self.step = np.repeat(np.arange(1, self.last + 1), 256)
        self.adv = np.concatenate([contest_log.advantage(z) for z in Z])
        self.T = np.array([z["n"].sum() for z in Z], float)
        self.Z = Z
        s = self.score.reshape(-1, 8)
        self.sd = np.repeat(s.std(1, ddof=1), 8)
        self.live = self.sd > 0


def centre(x):
    """minus the mean of the 8 answers to the same question. x: [answers, ...] numpy or torch"""
    y = x.reshape(-1, 8, *x.shape[1:])
    m = y.mean(1, keepdims=True) if isinstance(x, np.ndarray) else y.mean(1, keepdim=True)
    return (y - m).reshape(x.shape)


def windows(run, saves=None, b2=0.999, last=None):
    """like contest_window.windows, but saves may be thinned out. yields n,(first,last step),X [mats,5120,32],U[steps]"""
    sv = [0] + [s for s in (saves or contest_window.ready(run)) if last is None or s <= last]
    W = contest_window.weights(sv, contest_window.gradient_sizes(run), b2=b2)
    rho, U = contest_window.cut(W, sv)
    prev = torch.from_numpy(contest_log.B(run, 0).copy())
    old = None
    for n in range(len(sv) - 1):
        b = torch.from_numpy(contest_log.B(run, sv[n + 1]).copy())
        d = b - prev
        prev = b
        yield n, (sv[n] + 1, sv[n + 1]), (d - float(rho[n]) * old if n else d), U[n]
        old = d


def pairs(e, a, g):
    """better paid of two answers to the same question named: won, many (ties half). e,a,g: all answers in groups of 8"""
    E = e.reshape(-1, 8)
    A = a.reshape(-1, 8)
    b = A[:, :, None] > A[:, None, :] + 1e-6
    w = (E[:, :, None] > E[:, None, :]).astype(float) + 0.5 * (E[:, :, None] == E[:, None, :])
    return (w * b).sum((1, 2)), b.sum((1, 2))

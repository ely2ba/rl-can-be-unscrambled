"""Math-32B, first program: from the texts alone, the usual size of a push in every output (dim) and the main directions in which the
responses to a prompt differ (covariance of the pushes, every response at length 1, minus the mean of its prompt).

reads   tmp/tok/, dl/head.npy        writes  tmp/white.npz: dim, lam, U"""

import sys
from engine import *

head = Head()
g = torch.zeros(D, dtype=torch.float64)
m = 0
many = []
for s in range(3, STEPS, 12):
    p, V, n = pushes(s)
    v = V @ head.rows(p)
    g += (v**2 / (v**2).sum(1, keepdim=True).clamp_min(1e-30)).sum(0).double()
    m += len(v)
    many.append([(V != 0).float().sum(1).mean().item(), V.shape[1]])
dim = (g / m * D).sqrt().numpy()
say(
    "usual sizes: quantiles",
    np.quantile(dim, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1]).round(3),
    "| words touched by one answer, words of a step",
    np.mean(many, 0).round(),
)
head = Head(dim)
C = torch.zeros(D, D)
m = 0
for s in range(2, STEPS, 5):
    p, V, n = pushes(s)
    v = (V @ head.rows(p)).view(32, 16, D)
    v -= v.mean(1, keepdim=True)
    v = v.reshape(512, D)
    v /= v.norm(dim=1, keepdim=True).clamp_min(1e-30)
    C.addmm_(v.T, v)
    m += 512
    if s % 50 == 2:
        say("step", s, "own memory", round(rss(), 2), "free", round(free(), 1))
C /= m
say("covariance of", m, "answers, trace", float(C.diagonal().sum()))
lam, U = torch.linalg.eigh(C)
lam, U = lam.flip(0), U.flip(1).contiguous()
say(
    "main directions: share of the largest 1, 3, 10, 30, 100, 1000",
    [round(float(lam[:k].sum()), 3) for k in (1, 3, 10, 30, 100, 1000)],
    "above the mean",
    int((lam > 1 / D).sum()),
    "middle x 5120",
    round(float(lam[2560] * D), 3),
    "smallest",
    round(float(lam[-1] * D), 4),
)
b = U.view(torch.int32).numpy().astype(np.uint32)
np.savez(TMP + "white.npz", dim=dim, lam=lam.numpy(), U=((b + 0x8000) >> 16).astype(np.uint16))
W = whitener()
say("end", rss())

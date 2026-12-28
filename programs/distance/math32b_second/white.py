"""Math-32B, second program: from the texts alone, the usual size of a push in every output and the main directions in which the
responses to a prompt differ. The floor of the size is 0.1 of its mean (the first program has 0.05).

reads   b/ (fetch.py)        writes  b/white.npy, b/dim.npy"""

from base import *

U = Rows()
g = torch.zeros(D, dtype=torch.float64)
m = 0
O = []
for s in range(4, 300, 13):
    p, A, o = pushes(s)
    v = A @ U(p)
    g += (v**2 / (v**2).sum(1, keepdim=True).clamp_min(1e-30)).sum(0).double()
    m += len(v)
    O.append(o)
dim = (g / m * D).sqrt().numpy()
say("usual sizes", np.quantile(dim, [0, 0.01, 0.5, 0.99, 1]).round(3), "mean of 1 - foretold", np.mean(O).round(3))
U = Rows(dim)
K = torch.zeros(D, D)
m = 0
for s in range(1, 300, 6):
    p, A, o = pushes(s)
    v = (A @ U(p)).view(32, 16, D)
    v -= v.mean(1, keepdim=True)
    v = v.reshape(512, D)
    v /= v.norm(dim=1, keepdim=True).clamp_min(1e-30)
    K.addmm_(v.T, v)
    m += 512
K /= m
say("covariance of", m, "answers")
lam, Q = torch.linalg.eigh(K)
say("share of the largest 1, 10, 30, 100", [round(float(lam[-k:].sum() / lam.sum()), 3) for k in (1, 10, 30, 100)])
lam = lam.clamp_min(0)
Q *= torch.sqrt((0.1 / D) / (lam / lam.sum() + 0.1 / D))[None]
np.save(H + "white.npy", Q.numpy().astype(np.float32))
np.save(H + "dim.npy", dim)
say("end")

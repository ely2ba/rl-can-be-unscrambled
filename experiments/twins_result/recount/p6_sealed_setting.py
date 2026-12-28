"""my own rebuilding of the sealed program's setting, piece by piece: which piece makes the strength of the calculated push four times too low?"""

import io, contextlib

with contextlib.redirect_stdout(io.StringIO()):
    from p6b_strength import *
A_ = adam_weights(K)
rowsall = (n >= 1) & (Q.sum(1) > 1e-10) & (USED < 151643)
S1 = squares(s)
Y1 = replay(P[:, 0], S1)
# usual size of a row's pushes: running mean of the squared doses (no pay), floor .03 as in the exam package (pushes there are sums, not means over the answers of a step)
D2 = Q * (L.n / K) ** 2
V = np.zeros_like(D2)
v = 0.0
m = 0.0
for k in range(K):
    v = 0.95 * v + D2[:, k]
    m = 0.95 * m + 1
    V[:, k] = v / m
N = np.sqrt(V + 0.03**2)
F = P[:, 0] * (L.n / K)
c = (F / N * A_).sum(1)
ln = np.log(L.len)
lc = L.centre(ln)
Fl = (L.push(lc) * (L.n / K) / N * A_).sum(1)
sink = (A_ / N).sum(1)
pr = lambda a, b_, w_: (
    np.sum(w_ * (a - np.average(a, weights=w_)) * (b_ - np.average(b_, weights=w_)))
    / np.sqrt(np.sum(w_ * (a - np.average(a, weights=w_)) ** 2) * np.sum(w_ * (b_ - np.average(b_, weights=w_)) ** 2))
)


def lda(rowset, w_, a):
    Y = B0[rowset] * 1e6
    X_ = np.c_[c[rowset], sink[rowset], np.ones(rowset.sum())]
    for _ in range(2):
        A2 = (X_.T * w_) @ X_
        b_ = np.linalg.solve(A2, (X_.T * w_) @ Y)
        R2 = Y - X_ @ b_
        Kc = (R2.T * w_) @ R2 / w_.sum()
        a = np.linalg.solve(Kc, b_[0])
        a /= np.linalg.norm(a)
    return a


def factor(rowset, w_, dd, extra=True, name=""):
    yy = B0[rowset] @ dd * 1e6
    r0 = Y1[rowset]
    cc = c[rowset]
    Fx = np.c_[Fl[rowset], sink[rowset], np.ones(rowset.sum())] if extra else np.ones((rowset.sum(), 1))
    fit = lambda a, t: np.linalg.solve(
        ((np.c_[a, Fx]).T * w_) @ np.c_[a, Fx] + 1e-9 * np.eye(Fx.shape[1] + 1), ((np.c_[a, Fx]).T * w_) @ t
    )[0]
    b_, ins, re_ = fit(r0, yy), fit(cc, r0), fit(cc, yy)
    print(
        "%-66s corr replay-real %.2f, push-real %.2f, push-replay %.2f | strength %.1f | factor %.2f"
        % (name, pr(r0, yy, w_), pr(cc, yy, w_), pr(cc, r0, w_), b_, re_ / (b_ * ins))
    )


one = np.ones(rowsall.sum())
ten = (n >= 10) & rowsall
e2 = (B0**2).mean(1) * 1e12
factor(ten, np.ones(ten.sum()), d, False, "rows written 10 times, my direction, equal weights")
factor(rowsall, one, d, False, "all rows, my direction, equal weights")
factor(rowsall, one, d, True, "   with columns for length and sinking")
w2 = 1 / (e2[rowsall] + np.median(e2[rowsall]))
factor(rowsall, w2, d, True, "   rows weighed by their own size")
a1 = lda(rowsall, one, d)
print("cos between my direction and the inverse-covariance direction: %.2f" % abs(a1 @ d))
factor(rowsall, one, a1, True, "all rows, inverse-covariance direction, equal weights")
a2 = lda(rowsall, w2, d)
print("cos: %.2f" % abs(a2 @ d))
factor(rowsall, w2, a2, True, "all rows, inverse-covariance direction, weighed by own size")

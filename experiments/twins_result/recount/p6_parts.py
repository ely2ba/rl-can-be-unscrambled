"""rebuilding the sealed setting further: its three sinking columns, half of the length-weighted mean taken off, robust row weights from the rows' own sizes"""

import io, contextlib, itertools

with contextlib.redirect_stdout(io.StringIO()):
    from p6_sealed_setting import *
G = L.n / K


def nn(F, t, w):
    """least squares without negative parts, by trying all subsets"""
    best, out = np.inf, np.zeros(F.shape[1])
    M, q = (F.T * w) @ F, F.T @ (w * t)
    for r in range(1, F.shape[1] + 1):
        for j in map(list, itertools.combinations(range(F.shape[1]), r)):
            sc = np.sqrt(np.diag(M)[j]) + 1e-300
            b_ = np.linalg.solve(M[np.ix_(j, j)] / np.outer(sc, sc) + 1e-9 * np.eye(r), q[j] / sc) / sc
            if (b_ >= 0).all():
                e = b_ @ M[np.ix_(j, j)] @ b_ - 2 * b_ @ q[j]
                if e < best:
                    best = e
                    out = np.zeros(F.shape[1])
                    out[j] = b_
    return out


def fitw(X_, y_, w_):
    sc = np.sqrt(((X_**2).T * w_).sum(1)) + 1e-300
    Xs = X_ / sc
    return np.linalg.solve((Xs.T * w_) @ Xs + 1e-9 * np.eye(X_.shape[1]), (Xs.T * w_) @ y_) / (sc if y_.ndim == 1 else sc[:, None])


def rob(X_, y_, parts, rounds=6):
    s_ = parts.sum(1)
    m_ = np.median((y_ - np.median(y_)) ** 2)
    w_ = 1 / (s_ / np.median(s_) * m_ + m_)
    for _ in range(rounds):
        f_ = X_ @ fitw(X_, y_, w_)
        r_ = y_ - f_
        F_ = np.c_[parts, f_**2]
        v_ = np.full(len(r_), np.median(r_**2) / 0.455)
        for _ in range(4):
            c_ = nn(F_, np.minimum(r_**2, 9 * v_), 1 / v_**2)
            v_ = np.maximum(F_ @ c_, 1e-3 * np.median(F_ @ c_))
        w_ = np.minimum(1, 3 / np.maximum(np.abs(r_) / np.sqrt(v_), 1e-9)) / v_
    return w_, c_


# columns as in the exam package: every mark minus half of the length-weighted mean of its prompt; three sinking columns
def half(P_):
    w_ = L.len.astype(float)
    g = L.group
    M_ = np.stack([np.bincount(g, P_[:, j] * w_) for j in range(P_.shape[1])], 1) / np.bincount(g, w_)[:, None]
    return P_ - 0.5 * M_[g]


S_ = L.success.reshape(-1, 8).sum(1).astype(int)[L.group]
kindc = np.where(L.success > 0.5, 7 + S_, S_)
KM = np.eye(16)[kindc]
marks = half(np.c_[KM, L.centre(np.log(L.len)), s])
pushc = lambda a: ((L.push(a) * G) / N * A_).sum(1)
C16 = np.stack([pushc(marks[:, j]) for j in range(18)], 1)
Lam = np.zeros_like(D2)
v = 0.0
m = 0.0
dose = L.push(np.ones(L.n)) * G
for k in range(K):
    v = 0.95 * v + dose[:, k]
    m = 0.95 * m + 1
    Lam[:, k] = v / m
sinkc = np.stack([(0.05 / N * A_).sum(1), (Lam / N * A_).sum(1), (np.minimum(Lam, 0.05) / N * A_).sum(1)], 1)
q_ = np.flatnonzero(rowsall)
err = e2[q_]
kk = L.tok.astype(np.int64) * L.n + L.who
u_, inv_ = np.unique(kk, return_inverse=True)
c_ = np.bincount(inv_, L.used)
row_, an_ = u_ // L.n, u_ % L.n
st_ = L.step[an_]
E1 = np.bincount(row_, (c_ / N[row_, st_] * A_[st_]) ** 2, L.V)
E2 = np.bincount(row_, (c_ / N[row_, st_] * A_[st_] * s[an_]) ** 2, L.V)
parts = np.c_[err, E1[q_], E2[q_]]
claim = C16[q_, 17]
fixed = np.c_[C16[q_, 16], sinkc[q_]]
Yq = B0[q_] * 1e6
top = np.argsort(-n[q_])[:3000]
a = np.linalg.eigh(np.cov((Yq[top] / np.sqrt(err[top])[:, None]).T))[1][:, -1]
a *= np.sign(np.corrcoef(claim[top], Yq[top] @ a)[0, 1])
for _ in range(2):
    X_ = np.c_[claim, sinkc[q_]]
    w_, _c = rob(X_, Yq @ a, parts)
    b_ = fitw(X_, Yq, w_)
    R2 = Yq - X_ @ b_
    Kc = (R2.T * w_) @ R2 / w_.sum()
    a = np.linalg.solve(Kc, b_[0])
    a /= np.linalg.norm(a)
yq = Yq @ a
used = (np.abs(C16[q_, :16]) > 1e-12).sum(0) > 20
w_, mix = rob(np.c_[C16[q_][:, :16][:, used], fixed], yq, parts)


def fac(yq, w_, name, fixed=fixed, rep=Y1):
    r0 = rep[q_]
    b1_ = fitw(np.c_[r0, fixed], yq, w_)[0]
    ins = fitw(np.c_[claim, fixed], r0, w_)[0]
    re_ = fitw(np.c_[claim, fixed], yq, w_)[0]

    def partial(u, v):
        ru, rv = u - fixed @ fitw(fixed, u, w_), v - fixed @ fitw(fixed, v, w_)
        return (w_ * ru * rv).sum() / np.sqrt((w_ * ru**2).sum() * (w_ * rv**2).sum())

    print(
        "%-60s partial corr replay-real %.3f push-real %.3f push-replay %.3f | strength %.1f | factor %.2f"
        % (name, partial(r0, yq), partial(claim, yq), partial(claim, r0), b1_, re_ / (b1_ * ins))
    )


if __name__ == "__main__":
    print(
        "rows",
        len(q_),
        "cos of the direction with mine %.2f" % abs(a @ d),
        "| mix of the row noise (own size, equal, by pay, fitted^2)",
        mix,
        "| claimed success explains %.3f" % 0,
    )
    fac(yq, w_, "rebuilt sealed setting")
    fac(yq, np.ones(len(q_)), "the same, equal weights")
    fac(yq, w_, "the same without length and sinking", np.ones((len(q_), 1)))
    fac(yq, w_, "the same without the length", sinkc[q_])
    fac(yq, w_, "the same with length, without sinking", C16[q_, 16:17])
    print(
        "weights: quantiles relative to the median",
        np.round(np.quantile(w_ / np.median(w_), [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]), 3),
        " rows by weight: mean count of the 1 % heaviest",
        n[q_][w_ > np.quantile(w_, 0.99)].mean(),
    )

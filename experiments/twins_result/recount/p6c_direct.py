"""Point 6, direct test without any reader: the rows' real difference between the model with hidden fines and the clean one, beside the calculated difference"""

import io, contextlib

with contextlib.redirect_stdout(io.StringIO()):
    from p6b_strength import *
from made_up import adam

D2sum = np.sqrt(Q.sum(1)) * (L.n / K)


def slope(x, yy, w_):
    x = x - np.average(x, weights=w_)
    yy = yy - np.average(yy, weights=w_)
    b_ = (w_ * x * yy).sum() / (w_ * x * x).sum()
    e = yy - b_ * x
    return (
        b_,
        np.sqrt((w_**2 * x**2 * e**2).sum()) / (w_ * x * x).sum(),
        (w_ * x * yy).sum() / np.sqrt((w_ * x * x).sum() * (w_ * yy * yy).sum()),
    )


use = (n >= 1) & (D2sum > 0.3)
one = np.ones(use.sum())


def planned(s_, kind):
    M = np.stack([L.held[:, j] * (L.topic // 8 == T["subject"][s_][j]) for j in range(12)], 1)
    a2 = s - 0.5 * L.centre(M).sum(1)
    F2 = P[:, 0] - 0.5 * PH[s_].sum(1)
    if kind == "single":
        return replay(F2, squares(a2)) - replay(P[:, 0], squares(s))
    if kind == "sum":
        return replay(F2, F2**2 + squares(a2)) - replay(P[:, 0], P[:, 0] ** 2 + squares(s))


print("rows with a real push:", use.sum())
for kind in ("single", "sum"):
    y0 = replay(P[:, 0], squares(s)) if kind == "single" else replay(P[:, 0], P[:, 0] ** 2 + squares(s))
    b_s, e_s, r_s = slope(y0[use], (B0 @ d)[use] * 1e6, one)
    print(
        "replay with",
        "squares of the single pushes" if kind == "single" else "square of the sum and of the single pushes",
        "| the successes' strength in the clean model %.1f (corr %.2f)" % (b_s, r_s),
    )
    for s_ in ("s1", "s2"):
        x = planned(s_, kind)
        dr = (rows(s_) - B0) @ d * 1e6
        b_f, e_f, r_f = slope(x[use], dr[use], one)
        big = use & (np.abs(x) > 0.5)
        print(
            "   %s: strength of the trained fines, row by row: %.1f +- %.1f (corr %.2f) -> trained over calculated at the successes' strength %.2f +- %.2f | rows that should move by more than half a step: %d, correlation there %.2f"
            % (s_, b_f, e_f, r_f, b_f / b_s, e_f / b_s, big.sum(), np.corrcoef(x[big], dr[big])[0, 1])
        )
# no fitted strength at all: Adam's own learning rate, 32 entries, scatter of the states chosen so that the clean model's rows have the right size and spread
dice = np.random.default_rng(9)
tr, ca, e = {}, {}, []
for rho in (2.0, 2.5, 3.0):
    out = []
    for s_, o in (("s1", "s2"), ("s2", "s1")):
        Xs = np.concatenate([P[:, :1], PH[s_], PH[o]], 1)
        F2 = P[:, 0] - 0.5 * PH[s_].sum(1)
        uu = d * 32**0.5
        c, _ = read(B0, Xs, Q, n)
        t, se_ = read(rows(s_), Xs, Q, n)
        ks = []
        for r in range(2):
            st = dice.bit_generator.state
            b1 = adam(F2, Q * 0.15, uu, rho, dice, scale=1.0)
            dice.bit_generator.state = st
            b0 = adam(P[:, 0], Q * 0.15, uu, rho, dice, scale=1.0)
            ks.append(read(B0 + b1 - b0, Xs, Q, n)[0][:12])
        out.append(((t - c)[:12] / -0.5, (np.mean(ks, 0) - c[:12]) / -0.5, se_[:12]))
    a_, b_, e_ = (np.concatenate([o_[i] for o_ in out]) for i in range(3))
    w_ = 1 / e_**2
    f_ = lambda i: (w_[i] * a_[i] * b_[i]).sum() / (w_[i] * b_[i] ** 2).sum()
    bs = [f_(dice.integers(24, size=24)) for _ in range(1000)]
    print(
        "no fitted strength (learning rate alone, scatter %.1f): calculated fines read %.2f of their size, trained over calculated %.2f (%.2f to %.2f)"
        % (rho, np.average(b_, weights=w_), f_(np.arange(24)), *np.quantile(bs, [0.025, 0.975]))
    )

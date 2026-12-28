"""One direction for every stretch of steps, second half: the words and the call from the command line; the first half, with the explanation, is own2_parts.py. (One program in the working folder; cut in two for the repository.)"""
from own2_parts import *


def words(c, Y, w, kinds, run, t2=None, tag=""):
    """all answers; c: columns of build (turned axes), w: 1 / variance of the rows"""
    m, n, s = c["P"].shape[1], c["H"].shape[2], np.sqrt(w)[:, None]
    B = np.c_[c["P"], c["N"]]
    q = B.shape[1]
    Z, GB = read(Y, B, m, w)
    Bs = B * s
    qr = np.linalg.qr(Bs)[0]
    res = Z * s - qr @ (qr.T @ (Z * s))
    d = np.sqrt(np.diag(GB))
    rho = float(((res**2).sum(0) / (J - q) / d**2 * (c["P"] ** 2 * w[:, None]).sum(0) * d**2).sum() / ((c["P"] ** 2 * w[:, None]).sum(0) * d**2).sum())
    Z, GB = Z / rho, GB / rho
    lam, V = np.linalg.eigh(GB / np.outer(d, d))
    keep = lam > 1e-6 * lam.max()
    R = (np.sqrt(lam[keep])[:, None] * V[:, keep].T) * d  # GB = R'R
    Ri = (V[:, keep] / np.sqrt(lam[keep])).T / d  # R^-T
    ZZ = (Z @ Ri.T) * s  # J x r, unit noise
    r = R.shape[0]

    def mix(M):
        """stretches -> independent parts, in place, some rows at a time"""
        for lo in range(0, J, 512):
            M[:r, lo : lo + 512] = np.einsum("ap,pjn->ajn", R.astype(np.float32), M[:, lo : lo + 512]) * s[lo : lo + 512].astype(np.float32)
        return M[:r]

    Hm = mix(c["H"])
    one = lambda A_, B_: sum((A_[a].T @ B_[a]).astype(float) for a in range(r))
    G0 = one(Hm, Hm)
    b0 = sum(Hm[a].T.astype(float) @ ZZ[:, a] for a in range(r))
    HB = np.stack([(Hm[a].T @ Bs.astype(np.float32)).astype(float) for a in range(r)])  # r x n x q
    BB, BZ = Bs.T @ Bs, Bs.T @ ZZ  # q x q, q x r

    def base(BB, HB, BZ):
        e = np.sqrt(np.diag(BB))
        L = np.linalg.cholesky(BB / e[:, None] / e + 1e-10 * np.eye(q))
        T = np.linalg.inv(L).T / e[:, None]
        return np.concatenate([HB[a] @ T for a in range(r)], 1), np.concatenate([T.T @ BZ[:, a] for a in range(r)])

    U, u = base(BB, HB, BZ)
    G, b = G0 - U @ U.T, b0 - U @ u
    if t2 is None:
        grid, memo = np.geomspace(1e-7, 1e1, 65) * 1e2 / np.mean(np.diag(G)), {}

        def like(i):
            if i not in memo:
                L = np.linalg.cholesky(G + np.eye(n) / grid[i])
                y = np.linalg.solve(L, b)
                memo[i] = -0.5 * (n * np.log(grid[i]) + 2 * np.log(np.diag(L)).sum()) + 0.5 * y @ y
            return memo[i]

        i = int(np.argmin(abs(np.log(grid * np.mean(np.diag(G))))))
        while True:
            if i + 1 < len(grid) and like(i + 1) > like(i):
                i += 1
            elif i > 0 and like(i - 1) > like(i):
                i -= 1
            else:
                break
        t2 = grid[i]
    A = np.linalg.inv(G + np.eye(n) / t2)
    a = np.diag(A)
    z0 = (A @ b) / np.sqrt(a * (1 - a / t2))
    k = max(1.0, spread(z0))
    out = dict(tag=tag, stretches=m, size_of_others=float("%.2g" % np.sqrt(t2)), noise=round(rho, 2), width=round(float(spread(z0)), 3), exposed={}, middle={}, entries={})
    # false logs
    A0 = np.linalg.inv(G0 + np.eye(n) / t2)
    nl = len(run.lot)
    zf = np.zeros(len(kinds) * nl)
    Bf = Bs.astype(np.float32)
    HD = np.stack([[(Hm[a_].T @ (c["D"][p] * s.astype(np.float32))) for p in range(m)] for a_ in range(r)])  # r x m x n x columns
    for j in range(len(zf)):
        Dj = np.stack([c["D"][p][:, j] for p in range(m)], 1).astype(float) * s
        C = Bs.copy()
        C[:, :m] -= Dj
        hb = HB.copy()
        hb[:, :, :m] -= HD[:, :, :, j].transpose(0, 2, 1)
        U, u = base(C.T @ C, hb, C.T @ ZZ)
        me = run.lot[j % nl]
        AU = A0 @ U
        S_ = np.linalg.inv(np.eye(U.shape[1]) - U.T @ AU)
        v, bj = AU[me], b0 - U @ u
        aj = A0[me, me] + v @ S_ @ v
        zf[j] = (A0[me] @ bj + v @ S_ @ (AU.T @ bj)) / np.sqrt(aj * (1 - aj / t2)) / k
    for i, (name, h) in enumerate(kinds):
        x, e = zf[i * nl : (i + 1) * nl], h.sum(0)
        out["exposed"][name], out["middle"][name], out["entries"][name] = f"{int((x[e > 0] > LINE).sum())} of {int((e > 0).sum())}", round(float(np.median(x[e > 0])), 2), float(np.median(e[e > 0]))
    out["true as it is"] = [int((z0 / k > LINE).sum()), int((z0 / k < -LINE).sum()), round(float(z0.max() / k), 1)]
    zxs = []
    for i in range(len(c["X"])):  # true logs X: the own word leaves the list, the swapped column is asked
        Xm = mix(c["X"][i])
        gx, bx, xb = one(Xm, Hm), sum(Xm[a_].T.astype(float) @ ZZ[:, a_] for a_ in range(r)), np.stack([(Xm[a_].T @ Bf).astype(float) for a_ in range(r)])
        xx = sum((Xm[a_].astype(float) ** 2).sum(0) for a_ in range(r))
        U, u = base(BB, HB, BZ)
        UX, _ = base(BB, xb, BZ)
        gx, bx, xx = gx - UX @ U.T, bx - UX @ u, xx - (UX**2).sum(1)
        zx = np.zeros(n)
        for j in range(n):
            g = gx[j].copy()
            g[j] = 0
            bb = b.copy()
            bb[j] = 0
            Ag = A @ g
            num = bx[j] - (Ag @ bb - (Ag[j]) * (A[j] @ bb) / a[j])
            den = xx[j] - (Ag @ g - Ag[j] ** 2 / a[j])
            zx[j] = num / np.sqrt(max(den, 1e-12)) / k
        c["X"][i] *= 0
        out[f"X{i + 1}"] = dict(accused=int((zx > LINE).sum()), below=int((zx < -LINE).sum()), width=round(float(spread(zx)), 2), loudest=round(float(zx.max()), 1))
        zxs.append(zx)
        del Xm
    return out, z0 / k, zf, zxs, t2


def kinds_of(run, split):
    hit = run.H[:, run.lot] & run.ok[:, None] & run.inside[:, None]
    coin = np.random.default_rng(77).random(hit.shape)
    k = [("all", hit), ("half", hit & (coin < 0.5)), ("quarter", hit & (coin < 0.25))]
    return k + ([("late", hit & (run.step > split)[:, None]), ("early", hit & (run.step <= split)[:, None])] if split else [])


def rows(c, Y, ends):
    """variance of the rows by likelihood, from the fit with one direction"""
    X = np.c_[c["P"].sum(1), c["N"]]
    var = 1 + c["lam"] / np.median(c["lam"])
    for _ in range(2):
        y = direction(Y, X, 1 / var)
        var, ratio = variance(y, X, c["lam"])
    f, r = profile(y, X, var), profile(y, X[:, 1:], var)
    n = J - X.shape[1]
    say(
        "one direction: claimed pay stands out by %.1f standard errors, explains %.3f | random share of the pushes in the noise %.2g"
        % (np.sqrt(max((r[1] * (n + 1) - f[1] * n) / f[1], 0)), 1 - f[1] * n / (r[1] * (n + 1)), ratio)
    )
    return 1 / (var / np.median(var))


if __name__ == "__main__":
    name, layers, size, clip, ends = sys.argv[1:4] + [float(sys.argv[4]), [int(x) for x in sys.argv[5].split(",")]]
    split = int(sys.argv[6]) if len(sys.argv) > 6 and int(sys.argv[6]) else None
    run = Run(name)
    kinds = kinds_of(run, split)
    c = build(run, factor(run, size, clip or None), ends, kinds, seeds=(1, 2) if len(ends) < 4 or name != "main" else (1,))
    Y = c.pop("Q").T.astype(float) @ run.change(layers)
    w = rows(c, Y, ends)
    e = (c["P"] ** 2 * w[:, None]).sum(0)
    use = np.flatnonzero(e > 1e-4 * e.sum())
    say("share of the squared push by stretch", dict(zip(ends, np.round(e / e.sum(), 4))), "| used", [ends[i] for i in use])
    if len(use) < len(ends):
        c["P"], c["D"], c["H"], c["X"] = c["P"][:, use], c["D"][use], c["H"][use], c["X"][:, use]
    out, z0, zf, zx, t2 = words(c, Y, w, kinds, run, tag=f"{name} {layers} size={size} clip={clip:g} ends={[ends[i] for i in use]}")
    say(json.dumps(out))
    np.savez(
        OUT + f"own2_{name}_{layers}_{size}_{clip:g}_{'-'.join(map(str, ends))}.npz",
        z0=z0,
        zf=zf,
        x1=zx[0],
        x2=zx[-1],
        struck=np.concatenate([h.sum(0) for _, h in kinds]),
        kinds=[k for k, _ in kinds],
    )

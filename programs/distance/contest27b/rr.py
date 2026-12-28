"""Contest-27B: which of the four reward rules do the checkpoints show? From the normal equations of engine.py.

    python rr.py <folder of engine.py>        prints z of every rule for the first chain of every run; also a module

Readings kept by engine.py: 0 the true rule, 1 the true rule with the direction of the first two checkpoints, 2 to 5 each rule with its own
direction from the chain, 6 to 9 each rule with the direction of the first two checkpoints."""

from ana import *


def base(o, J, line):
    f, g = 1 / o.rows[J, 6], 5120 / o.yy[J, line]
    e = lambda x, w: np.tensordot(w, x[J].astype(float), 1)
    return e(o.A, f**2 * g), e(o.b[..., line], f * g)


def zrule(o, J, first=2):
    """z of every given rule, each with its own direction"""
    z = []
    for k in range(4):
        A, b = base(o, J, first + k)
        i = o.names.index(f"rule{k}")
        z.append(b[i] / np.sqrt(max(A[i, i], 1e-30)))
    return np.array(z)


def line(o, J, a, b, ln, strength=True, extra=()):
    """position between rule a (0) and rule b (1): regression on [P_a, P_b - P_a] and, if wanted, the same two times log length. ->
    position, its error by noise, strength, z of strength, the 2 x 2 system"""
    n = len(o.names)
    E = np.eye(n)
    i = lambda s: E[o.names.index(s)]
    M = [i(f"rule{a}"), i(f"rule{b}") - i(f"rule{a}")]
    if strength:
        M += [i(f"rule{a} x log length"), i(f"rule{b} x log length") - i(f"rule{a} x log length")]
    for c in extra:
        M.append(i(c))
    M = np.array(M)
    A, q = base(o, J, ln)
    A, q = M @ A @ M.T, M @ q
    Ai = pinv(A)
    w = Ai @ q
    x = w[1] / w[0]
    g = np.array([-x, 1]) / w[0]
    return x, np.sqrt(g @ Ai[:2, :2] @ g), w[0], w[0] / np.sqrt(Ai[0, 0]), (A, q)


if __name__ == "__main__":
    PAIR = {
        "rl": [(0, 2), (0, 1), (2, 3)],
        "rl75c": [(0, 1), (0, 2), (1, 2)],
        "rl32": [(2, 3), (0, 3), (0, 2)],
        "rl32f": [(2, 3), (0, 3), (0, 2)],
        "rl32n": [(0, 2), (0, 1), (2, 3)],
    }
    for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
        o = Out(f)
        J = o.of(0)
        z = zrule(o, J)
        print(
            f"{o.run:18s} true {o.k} | z of the rules (own direction) "
            + " ".join(f"{v:5.1f}" for v in z)
            + f" -> {int(z.argmax())} | known direction "
            + " ".join(f"{v:5.1f}" for v in zrule(o, J, 6))
        )
        for a, b in PAIR[kind(o.run)[0]]:
            print(
                f"      {a}->{b}: "
                + " | ".join(
                    f"dir {nm}{' +length' if st else ''} {x:+.2f}+-{1.96 * s:.2f}"
                    for nm, ln in (("claimed", 2), ("winner", 2 + int(z.argmax())), ("a", 2 + a), ("b", 2 + b))
                    for st in (False, True)
                    for x, s, *_ in [line(o, J, a, b, ln, st)]
                )
            )

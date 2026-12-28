"""Repair-30B, second program: which pairs of checkpoints. A grid is a spacing and a first checkpoint; every pair that is k steps apart
belongs to one grid of its spacing. A module."""


def pairs(run):
    last = {1: 200, 2: 130}[run]
    P = []
    for k in (10, 20, 40, 80, 90, 120, 190):
        if 10 + k <= last:
            P += [(a, a + k) for a in range(10, last - k + 1, 10)]
    return P + ([(0, 10), (0, 200), (0, 100), (100, 200)] if run == 1 else [(0, 10), (0, 130)])


def grid(a, b):
    return (
        ("start", a % (b - a) if b - a < 100 or a else 0, b - a)
        if (a == 0 or (a, b) == (100, 200))
        else ("saves", 10 + (a - 10) % (b - a), b - a)
    )


def grids(run):
    G = {}
    for a, b in pairs(run):
        G.setdefault(grid(a, b), []).append((a, b))
    return G


if __name__ == "__main__":
    for r in (1, 2):
        print(r, len(pairs(r)))
        [print("  ", g, p) for g, p in grids(r).items()]

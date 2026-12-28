"""My own judge of the texts (no weight is opened): how much does a response look like a success? Ridge regression from the words of the list to the success, inside each question, learned
from the other half of the questions of the TRUE log.
A false log of word j is suspicious if the logged failures that hold the word look better than the other logged failures of the same question (the word's own coefficient taken out). Alarm
line: so high that as many true logs X ring as with the weights.
    python judge_own.py <main|run3> <number of accused X> [second number]"""

import sys
from own import *


def answers(run, look, b, H, marks):
    """one number per column of H: failures with the word against failures without it, inside the question, in standard errors. marks: [R] or [R, columns] logged success"""
    f = ~marks if marks.ndim == 2 else np.repeat(~marks[:, None], H.shape[1], 1)
    f = f & run.inside[:, None]
    L = look[:, None] - H * b  # the word's own part is taken out
    G = len(run.size)
    o = np.argsort(run.g, kind="stable")
    st = np.r_[0, np.cumsum(run.size)[:-1]]
    add = lambda X: np.add.reduceat(X[o], st, 0)
    n, nh, s, sh, ss = add(f.astype(np.float32)), add((f & H).astype(np.float32)), add(f * L), add((f & H) * L), add(f * L**2)
    n0 = n - nh
    ok = (nh > 0) & (n0 > 0)
    mean = s / np.maximum(n, 1)
    num = np.where(ok, sh - nh * mean, 0).sum(0)
    v = np.where(ok, ss - n * mean**2, 0).sum(0) / np.maximum(np.where(ok, n - 1, 0).sum(0), 1)
    return num / np.sqrt(np.maximum(v * np.where(ok, nh * n0 / np.maximum(n, 1), 0).sum(0), 1e-12))


if __name__ == "__main__":
    run = Run(sys.argv[1])
    R, W = run.H.shape
    H = run.H.astype(np.float32)
    C = run.centred(H)
    y = run.centred(run.ok[:, None].astype(np.float32))[:, 0]
    half = np.random.default_rng(5).permutation(len(run.size)) % 2
    for lam in (30.0, 300.0, 3000.0):
        look, B = np.zeros(R, np.float32), np.zeros((2, W), np.float32)
        for h in (0, 1):
            t = (half[run.g] != h) & run.inside
            B[h] = np.linalg.solve((C[t].T @ C[t]).astype(float) + lam * np.eye(W), C[t].T @ y[t])
            look[half[run.g] == h] = H[half[run.g] == h] @ B[h]
        b = B[half[run.g]]  # [R, W]: coefficient that was used for this response
        r = np.corrcoef(run.centred(look[:, None])[run.inside, 0], y[run.inside])[0, 1]
        x = np.concatenate([answers(run, look, b[:, lo : lo + 300], swap_[:, lo : lo + 300], run.ok) for swap_ in (swap(run, 1),) for lo in range(0, W, 300)])
        z0 = np.concatenate([answers(run, look, b[:, lo : lo + 300], run.H[:, lo : lo + 300], run.ok) for lo in range(0, W, 300)])
        hit = run.H[:, run.lot] & run.ok[:, None] & run.inside[:, None]
        coin = np.random.default_rng(77).random(hit.shape)
        z = [answers(run, look, b[:, run.lot], run.H[:, run.lot], run.ok[:, None] & ~(hit & (coin < f))) for f in (1.0, 0.5, 0.25)]
        for k in map(int, sys.argv[2:]):
            line = np.sort(x)[::-1][k]  # exactly k true logs X lie above it
            say(
                f"{run.name} ridge {lam:.0f} | look against success inside the question r = {r:.2f} | line {line:.2f} ({k} of {W} true logs X above it; as it is: {(z0 > line).sum()}) | false logs"
                " exposed",
                [int((q > line).sum()) for q in z],
                "middle",
                [round(float(np.median(q)), 1) for q in z],
            )

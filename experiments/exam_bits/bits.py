"""The exam's test of false logs with one bit per word instead of the weights; rules: plan.txt. EXAM_WORK: the folder of tables.py.
    python bits.py full|axis|log C|T <file for the result>
full: the exam's own reader (check of the tables); axis: direction by the leading axis of all changes, no reward used (MAIN); log: the exam's direction (SIDE)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exam"))
from base import say, wls  # noqa: E402  (before numpy: one thread)
import numpy as np  # noqa: E402
import twologs  # noqa: E402
import twosums  # noqa: E402
import world  # noqa: E402
from pick import pick  # noqa: E402

twosums.BLOCK = 1.2e9                                                      # more rows at a time than on the day of the exam: fewer passes over the log, the same sums


def axis(Y):
    """leading eigenvector of the changes of all rows, as logcheck/rows.reading_direction finds it"""
    return np.linalg.eigh(Y.T @ Y)[1][:, -1]


class Bits(world.World):
    """World, but of every row only the side is known to which it moved along the direction"""
    def __init__(s, run, a, b, course=False, direction=None):
        s.run, s.a, s.b, s.known, s.course, s.first = run, a, b, None, None, None
        s.n = n = run.each
        Y, err, _ = run.change(a, b)
        B, s.C, e2, wr, XP = s.sums(course)
        s.q = q = np.flatnonzero((wr > 0) & (err[:, -1] > 0) & (e2[:, 0] > 0))
        side = np.sign(Y[q] @ (axis(Y[q]) if direction is None else direction))     # all that leaves the lab
        del Y, err
        E = e2[q, 1]
        s.h2 = E + 2 * np.median(E)
        s.graded = s.rest(B, n)
        s.split(B, n)
        s.dir, s.y = np.ones(1), side * np.sqrt(s.h2)
        if course:
            s.learn(XP, s.y)
            s.split(s.sums(False)[0], n)
        K = s.K[q]
        s.used = (np.abs(K) > 1e-12).sum(0) > 20
        s.X0 = np.c_[K[:, s.used], s.fixed()]
        s.fit()
        if s.un < 0:                                                       # the log says which side is up
            s.y = -s.y
            s.fit()

    def learn(s, XP, y):
        """as in World, with the weights of the bits"""
        q, m, w = s.q, XP.shape[1], 1 / s.h2
        F = np.c_[XP[q], s.fixed()]
        u0 = abs(wls(np.c_[s.claim[q], s.fixed()], y, w)[0])
        D = np.diff(np.eye(m), axis=0)
        M = (F * w[:, None]).T @ F
        M[:m, :m] += D.T @ D / (.5 * u0) ** 2
        u = np.linalg.solve(M + 1e-12 * np.diag(np.diag(M)), F.T @ (w * y))[:m]
        u = np.maximum(u * np.sign(u.sum()), 0)
        s.piece = u / u.mean()
        s.course = np.zeros(s.run.last + 1)
        s.course[1:] = s.piece[s.run.pieces()[1:]]

    def fit(s):
        s.w, s.mix, s.v = 1 / s.h2, None, s.h2
        s.un = float(wls(np.c_[s.claim[s.q], s.fixed()], s.y, s.w)[0])


if __name__ == "__main__":
    how, reader, out = sys.argv[1:4]
    run, _ = pick("exam")
    if how != "full":
        d = None
        if how == "log":
            W = world.World(run, 0, run.last, course=reader == "C")
            d = W.dir
            Y = run.change(0, run.last)[0][W.q]
            say("the exam's direction and the leading axis: cosine %.3f" % abs(axis(Y) @ d / np.linalg.norm(d)))
        twologs.World = lambda run, a, b, course: Bits(run, a, b, course, d)
    say(how, reader)
    twologs.test(run, reader, out)

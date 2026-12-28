"""common parts: evidence of a row for a step that is treated as lost"""
import sys, os, time, json; sys.path.insert(0, "/tmp/claude-0/s/625040582971/scratchpad/plan71")
from load import *
SPECIAL = 151643
class View:
    """case c; step s taken as lost. testable: no other logged step of the ten steps before the interval and of the interval had the token in a trained view."""
    def __init__(self, c):
        self.c, self.VT = c, {s: c.log[s].view_trained > 0 for s in c.log}
    def interval(self, s): a = (s - 1) // 10 * 10; return a, a + 10
    def rows(self, s, practice=True):
        c = self.c; a, b = self.interval(s); z = np.zeros(V, int); ch, pr, nx = c.changed[b].astype(int), c.changed[a].astype(int) if a in c.changed else z, c.changed[b + 10].astype(int) if b + 10 in c.changed else z
        E = np.zeros(V, bool)
        for q in range(max(1, a - 9), b + 1):
            if q in c.log and q != s: E |= self.VT[q]
        N = np.zeros(V, bool); full = True
        for q in range(b + 1, b + 11):
            if q in c.log: N |= self.VT[q]
            elif q != c.info["missing_step"]: full = False
        test = ~E; test[SPECIAL:] = False; own = self.VT[s] if practice else np.zeros(V, bool); late = s - a >= 9 and b + 10 in c.changed and full
        nt = test & ~N if late else np.zeros(V, bool)
        moved = (ch >= 5) & (ch > pr) | nt & (nx >= 5) & (nx > pr); silent = (ch == 0) & (~nt | (nx == 0)); cl = np.where(moved, 2, np.where(silent, 0, 1))
        if practice: bad = test & moved & ~own; test = test & ~bad          # rows of the really hidden step or of old pushes: known not to be s
        return test, cl, own, dict(a=a, b=b, place=s - a, late=late, nexttest=nt)

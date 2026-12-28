"""Shared pieces: windows, free tokens, pushed rows. All per case; nothing is read but the case folder, the library and the token table."""
from load import *
CASES = ("01", "06", "07", "08", "09", "12", "13", "16")
class Step:
    """The hidden step of a case (lost=None), or a logged step of the same interval treated as lost (practice)."""
    def __init__(self, c, lost=None):
        I = c.info; self.c, self.h, self.a, self.b, self.nx = c, I["missing_step"], I["checkpoint_before"], I["checkpoint_after"], I["checkpoint_after"] + 10; b = self.b; self.lost = lost if lost else self.h
        self.win = [s for s in range(b - 19, b + 1) if s in c.log and s != lost]; self.nxt = [s for s in range(b + 1, b + 11) if s in c.log]
        T = np.zeros(V, bool); N = np.zeros(V, bool); W = np.zeros(V, bool); WN = np.zeros(V, bool); GR = np.zeros(V, np.float32)
        for s in self.win: L = c.log[s]; T |= L.view_trained > 0; W |= L.own_trained > 0
        for s in self.nxt: L = c.log[s]; N |= L.view_trained > 0; WN |= L.own_trained > 0
        self.T, self.N, self.W, self.WN = T, N, W, WN; da, db, dn = (c.changed[k].astype(int) for k in (self.a, b, self.nx)); sa, sb, sn = (c.size[k].astype(float) for k in (self.a, b, self.nx)); self.da, self.db, self.dn, self.sa, self.sb, self.sn = da, db, dn, sa, sb, sn
        hid = np.zeros(V, bool)
        if lost:                                                            # rows without any logged cause belong to the hidden step, not to the practice step
            T2 = T | (c.log[lost].view_trained > 0); hid = ~T2 & (db >= 3)
        self.free = ~T & ~hid; self.k = I["updates_from_the_missing_step_to_the_checkpoint"][0] - 1 if not lost else 4 * (b - lost)   # updates between the end of the step and the checkpoint
        near = self.k <= 7                                                 # the push shows mostly in the next interval: rows whose token the next logs do not show may be judged by both intervals
        two = near & ~N; tot = db + np.where(two, dn, 0); old = np.where(da > 0, da * .12 + 2, 0)      # what may be left of older pushes
        self.tot = tot; self.pushed = self.free & (tot >= 3) & (tot > old) & (db >= 1) if near else self.free & (db >= 3) & (db > old)
        self.testable = self.free & (da <= 60)                              # rows with a large movement in the interval before cannot be judged when they did not move
def table(lib, st):
    """per library text: testable tokens, pushed tokens, unmoved tokens"""
    t = lib.tok; own = lambda q: np.add.reduceat(np.r_[q[t].astype(np.int32), 0], lib.at[:-1].astype(np.int64)) * (np.diff(lib.at) > 0)
    m = own(st.pushed); still = own(st.testable & ~st.pushed & (st.tot <= 0)); little = own(st.testable & ~st.pushed & (st.tot > 0)); return m, still, little

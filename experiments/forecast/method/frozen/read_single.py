"""Single answers. python read_single.py <world>. For every answer the number read from the pressed change of its own stretch (and from first-and-last): push x pressed change, the direction once from all questions, once from each half of the questions. Kept in single.npy: own stretch (all, even, odd questions' direction; what pay and controls leave over), the same four for first-and-last. Share of the pairs of answers to one question in which the better paid one is read higher; an answer of an even question is read along the direction taught by the odd ones and the other way round."""
import sys; sys.path.insert(0, "/tmp/claude-0/s/625040582971/scratchpad/plan49/cue/code")
from world import *
w = World(sys.argv[1]); o = json.load(open(w.out + "words.json")); rule = o["rule"]; a, live = RU.pay(w.marks[:w.steps], w.cut[:w.steps], *rule[:2]); Y = np.load(w.out + "pressed.npy"); head = Head(np.load(TMP + "white.npz")["dim"]); S = head.right(T_(Y.reshape(-1, D)).T.contiguous()); E = np.zeros((w.steps, 512, 8), np.float32); en = 4 * w.M
for s in range(w.steps):
    p, V, n = pushes(s); c = 4 * (s // 50); k = T_(form(n, rule[2]).astype(np.float32))[:, None]; E[s] = (k * (V @ S[T_(p)][:, [c, c + 1, c + 2, c + 3, en, en + 1, en + 2, en + 3]])).numpy()
    if s % 50 == 0: say("step", s, "own memory", round(rss(), 2))
np.save(w.out + "single.npy", E); even = np.tile(np.repeat(np.arange(32) % 2 == 0, 16), (w.steps, 1)); own, ends = np.where(even, E[..., 2], E[..., 1]), np.where(even, E[..., 6], E[..., 5])
def pairs(e, a): e, a = e.reshape(-1, 16), a.reshape(-1, 16); b = a[:, :, None] > a[:, None] + 1e-6; return ((e[:, :, None] > e[:, None]) & b).sum((1, 2)), b.sum((1, 2))
res = {}
for nm, e in (("one change", own), ("first and last", ends)):
    x, m = pairs(e, a); rng = np.random.default_rng(1); i = rng.integers(len(x), size=(1000, len(x))); q = x[i].sum(1) / m[i].sum(1); ch = np.repeat(np.arange(w.steps) // 50, 32); res[nm] = dict(share=float(x.sum() / m.sum()), low=float(np.quantile(q, .025)), high=float(np.quantile(q, .975)), pairs=int(m.sum()), each=[float(x[ch == c].sum() / m[ch == c].sum()) for c in range(w.M)]); print(nm, {k: (np.round(v, 4) if not isinstance(v, list) else np.round(v, 3).tolist()) for k, v in res[nm].items()}, flush=True)
json.dump(res, open(w.out + "single.json", "w"), indent=0); say("end")

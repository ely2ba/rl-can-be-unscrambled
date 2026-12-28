"""The hidden step, second version: token-specific evidence plus the clock (all rows of a text at one of the four updates)."""
import sys, time, json; t0 = time.time()
from core import *
def clock(n, c):
    o = np.load(f"dates_{n}.npy"); lo, hi = c.info["updates_from_the_missing_step_to_the_checkpoint"]; R = np.zeros((V, 4), np.float32); has = np.zeros(V, bool); drop = []; best = np.zeros(V, int)
    for r in o:
        w, s, L = int(r[0]), float(r[2]), r[3:].astype(float); near = L[max(lo - 3, 0):hi + 2]
        if near.max() < L.max() - 3 and s < .5 or near.max() < L.max() - 12: drop.append(w); continue
        l = L[lo - 1:hi].copy()
        if lo > 1: l[0] = max(l[0], L[lo - 2] - .5)
        l[-1] = max(l[-1], L[hi] - .5); R[w] = l; has[w] = True; best[w] = 1 + int(l.argmax())
    pi = np.full(4, .25)
    for _ in range(30): p = np.exp(R[has] - R[has].max(1, keepdims=True)) * pi; p /= p.sum(1, keepdims=True); pi = p.mean(0)
    E = np.exp(R - R.max(1, keepdims=True)); r = np.where(has[:, None], np.log(np.maximum(E, np.exp(-6)) / np.maximum((E * pi).sum(1, keepdims=True), 1e-9)), 0).astype(np.float32); post = np.where(has[:, None], E * pi / np.maximum((E * pi).sum(1, keepdims=True), 1e-9), 0); return r, has, best, post, pi, drop
def show(F, st, o, best, post, more=3):
    def T(x): return " ".join(repr(TOKEN[t]) + (f"@{best[t]}" + ("" if post[t].max() > .8 else "?") if best[t] else "") + ("*" if st.virgin[t] else "") for t in x)
    lib = F.lib; s = f"[{o['case']}:{o['no']}] score {o['score']:.0f} | {o['new']} new of {o['pushed']} pushed, {o['still']} still, {o['open']} open | {o['virgin']} never moved before | update {o['update'] + 1} {o['u4']} | {o['text']} {str(lib.name(o['text']))[:210]}\n      rows: {T(o['rows'][:40])}"
    if o["old"]: s += f"\n      explained before: {T(o['old'][:10])}"
    if o["stillrows"]: s += f"\n      still: {T(o['stillrows'][:14])}"
    for q in o["twins"][:3]: s += f"\n      TWIN {q['score']:.0f}: {q['new']} new, {q['still']} still, {q['open']} open | {q['text']} {str(lib.name(q['text']))[:180]}"
    for q in o["rivals"][:more]: s += f"\n      rival {q['score']:.0f}: {q['new']} new, {q['still']} still, {q['open']} open | {q['text']} {str(lib.name(q['text']))[:180]}"
    return s
if __name__ == "__main__":
    F = Finder()
    for n in sys.argv[1:]:
        c = Case(f"case_{n}"); r, has, best, post, pi, drop = clock(n, c); st = State(c, None, drop); out, left = F.greedy(st, r)
        for i, o in enumerate(out): o["no"], o["case"] = i, n
        json.dump(dict(groups=out, left=[int(x) for x in np.flatnonzero(left)]), open(f"h2_{n}.json", "w")); f = open(f"h2_{n}.txt", "w")
        print(f"case {n} {st.run} hidden {st.h}: judged {st.judge.sum()}, pushed {st.pushed.sum()} (never moved before {(st.pushed & st.virgin).sum()}, dropped {len(drop)}), dated {(has & st.pushed).sum()}, shares of the updates {np.round(pi, 2)}, base rates {np.round(st.rates, 4)} | groups {len(out)} rows {sum(o['new'] for o in out)} | {time.time() - t0:.0f}s", file=f)
        for o in out: print(show(F, st, o, best, post), file=f)
        L = np.flatnonzero(left); al, sz = c.out_along[st.b], c.out_size[st.b]; print(f"left {len(L)}", file=f)
        for u in (0, 1, 2, 3, 4): print(f"  update {u}:", " ".join(f"{TOKEN[w]!r}" + ("*" if st.virgin[w] else "") + f"[{al[w]:+.0f}/{sz[w]:.0f}]" for w in L if best[w] == u), file=f)
        f.close(); print(n, "done", f"{time.time() - t0:.0f}s", flush=True); del c

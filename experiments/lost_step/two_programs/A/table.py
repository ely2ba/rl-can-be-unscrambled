"""Names for the hidden steps with confidences from the practice steps (support tables)."""
import sys, json, time; t0 = time.time()
from hidden2 import *
from support_cmd import norm
from collections import Counter
def conf_file(rows, share, n):
    r = 0 if rows == 2 else 1 if rows == 3 else 2 if rows <= 5 else 3
    if share >= .95: return ((.68, .80, .85), (.77, .91, .93), (.88, .95, .95), (.90, .96, .96))[r][0 if n == 1 else 1 if n < 5 else 2]
    return (.78, .85, .88, .89)[r] if share >= .8 else (.60, .70, .80, .78)[r] if share >= .5 else .42 if share >= .2 else .2
def conf_cmd(rows, share, own, virginstill):
    if own >= 3: p = (.6 if rows < 6 else .78) if share >= .9 else (.5 if rows < 6 else .65) if share >= .5 else .35
    elif own == 2: p = (.5 if rows < 6 else .6) if share >= .9 else .45 if share >= .5 else .3
    elif share >= .9: p = .4 if rows < 6 else .35 if rows < 13 else .5
    else: p = .25
    return p * (.6 if virginstill else 1)
if __name__ == "__main__":
    F = Finder(); lib, key, names = F.lib, F.key, F.names; NK = [(q[0], q[1], norm(q)) for q in names]; ids = {k: j for j, k in enumerate(dict.fromkeys(NK))}; nk = np.array([ids[k] for k in NK]); NN = list(ids)
    for n in sys.argv[1:]:
        c = Case(f"case_{n}"); r, has, best, post, pi, drop = clock(n, c); st = State(c, None, drop); neg = F.add(np.where(st.pushed, 0, st.W)); out = []
        for o in json.load(open(f"f1_{n}.json")):
            w = np.array(o["rows"]); q = np.zeros(V, bool); q[w] = True; k = F.add(q); s = F.add(np.where(q, st.W, 0)) + neg; full = k >= .8 * len(w)
            if not full.any(): continue
            m = s[full].max(); ok = np.flatnonzero(full & (s >= m - 6)); C = Counter(nk[key[ok]].tolist()); tot = len(ok); L = []
            for j, v in C.most_common(8):
                idx = ok[nk[key[ok]] == j]; i = idx[np.argmax(s[idx] + .5 * np.array([lib.texts[x][0] == "view" for x in idx]))]; kind = str(F.kinds[i]); isfile = NN[j][1] == "path"; own = isfile and bool(MADE.match(NN[j][2])); vs = int(st.virgin[lib.tokens(i)[st.still[lib.tokens(i)]]].sum())
                p = .15 if own else conf_file(len(w), v / tot, tot) if isfile else conf_cmd(len(w), v / tot, v, vs) if kind in ("search", "listing") else .05
                L.append(dict(p=round(p, 2), text=int(i), key=[NN[j][0], NN[j][1], NN[j][2]], kind=kind, count=v, of=tot, gap=round(float(m - s[i]), 1), rows=int(k[i]), still=int(st.still[lib.tokens(i)].sum()), virginstill=vs, own=own))
            L.sort(key=lambda x: (-x["p"], x["gap"])); free = 1.
            for x in L: x["p"] = round(min(x["p"], max(free, .02)), 2); free -= x["p"]
            out.append(dict(no=o["no"], score=o["score"], rows=o["rows"], virgin=o["virgin"], update=o["update"], u4=o["u4"], dated=o["dated"], names=L))
        json.dump(out, open(f"t_{n}.json", "w")); print(f"\n##### case {n} ({time.time() - t0:.0f}s)")
        for o in out:
            for j, x in enumerate(o["names"][:3]):
                if j and x["p"] < .12: continue
                print((f"#{o['no']:2d} s{o['score']:.0f} r{len(o['rows'])}({o['virgin']}*) u{o['update']}{'' if sorted(o['u4'])[-2] < -5 else '?'}" if j == 0 else "          ") + f" {x['p']:.2f} {'OWN ' if x['own'] else ''}{x['kind']} {x['count']}/{x['of']} gap {x['gap']} still {x['still']}{'!' if x['virginstill'] else ''} [{x['text']}] {lib.repositories[x['key'][0]] if x['key'][0] >= 0 else None} {x['key'][2][:120]}")
        del c

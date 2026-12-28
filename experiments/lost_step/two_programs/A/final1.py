"""Hidden steps: for every group of rows the candidates (files and commands), judged with the clock, and what each explains or not."""
import sys, json, time; t0 = time.time()
from hidden2 import *; from cands import *
F = Finder()
for n in sys.argv[1:]:
    c = Case(f"case_{n}"); r, has, best, post, pi, drop = clock(n, c); st = State(c, None, drop); J = json.load(open(f"h2_{n}.json")); out = []
    for o in J["groups"]:
        C = candidates(F, st, o["rows"], r); C = [q for q in C if q["score"] > C[0]["score"] - 14]; u = np.zeros(4)
        for w in o["rows"]: u += r[w]
        out.append(dict(no=o["no"], score=o["score"], rows=o["rows"], update=int(u.argmax()) + 1, u4=[round(float(x), 1) for x in u - u.max()], dated=int(has[o["rows"]].sum()), virgin=int(st.virgin[o["rows"]].sum()), cands=C))
    json.dump(out, open(f"f1_{n}.json", "w")); print(n, len(out), f"{time.time() - t0:.0f}s", flush=True); del c

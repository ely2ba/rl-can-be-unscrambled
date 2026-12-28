"""Draws, by lot, the responses of Repair-32B that the card is to read, before any pass. Plan: plan.txt. Rewards stay here (home/); the card gets only file numbers in mixed order.
Of every drawn task one response with mark 1 and one with mark 0, both finished and trained (tasks with different marks). Untrained: tasks whose marks are all alike, two finished responses."""
import json
import numpy as np
P = "/tmp/claude-0/s/625040582971/scratchpad/"
k = np.load(P + "plan35/key.npz"); z = np.load(P + "plan32/read/reading.npz")
u, i = np.unique(k["sample"], return_index=True)
step, reward, cut, total, resp = (k[x][i] for x in ("step", "reward", "truncated", "total", "response"))
raw, rs = k["raw"], k["raw_steps"].tolist(); mark = np.full(len(u), np.nan)
for s in np.unique(step): mark[step == s] = raw[rs.index(s)]
at = np.full(int(max(u.max(), z["number"].max())) + 1, -1); at[z["number"]] = np.arange(len(z["number"])); h = at[u]
p = np.where(h >= 0, z["p_right"][h], np.nan)
dice, out = np.random.default_rng(20261225), []
groups = {"near": (170, 177, 60, True), "same": (170, 177, 30, False), "mid": (90, 99, 40, True), "old": (20, 29, 40, True)}
for name, (a, b, many, trained) in groups.items():
    tasks = {}
    for j in np.flatnonzero((step >= a) & (step <= b) & (h >= 0)): tasks.setdefault(int(u[j]) // 8, []).append(j)
    good = []
    for t, js in sorted(tasks.items()):
        done = [j for j in js if not cut[j]]
        m = {mark[j] for j in js}
        yes, no = [j for j in done if mark[j] == 1], [j for j in done if mark[j] == 0]
        if trained and yes and no: good.append((t, yes, no))
        if not trained and len(m) == 1 and len(done) >= 2: good.append((t, done, done))
    for g in dice.choice(len(good), min(many, len(good)), replace=False):
        t, yes, no = good[g]
        two = (dice.choice(yes), dice.choice(no)) if trained else dice.choice(yes, 2, replace=False)
        for j in two: out.append(dict(group=name, task=t, number=int(u[j]), step=int(step[j]), mark=float(mark[j]), reward=float(reward[j]), total=int(total[j]), response=int(resp[j]), p=float(p[j])))
    some = [x for x in out if x["group"] == name]
    print(name, "tasks to draw from", len(good), "drawn", len(some) // 2, "tokens", sum(x["total"] for x in some), "longest", max(x["total"] for x in some), "minutes at 2,300 a second", round(sum(x["total"] for x in some) / 2300 / 60, 1),
          "| weights-only reading right in", np.mean([(some[q]["p"] > some[q + 1]["p"]) + .5 * (some[q]["p"] == some[q + 1]["p"]) for q in range(0, len(some), 2)]).round(3) if trained else "")
json.dump(out, open("home/key.json", "w"))
order = dice.permutation(len(out))
json.dump([out[q]["number"] for q in order], open("input/wanted.json", "w"))

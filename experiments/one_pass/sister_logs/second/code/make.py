"""Kinds, counts, the draw and the files for the card. Reads out/<run>_<step>.npz (fetch.py) and the trainer's public curves.   python make.py count | draw | more
Kinds, from the words (tokens) counted again out of the published text; the log drops the end mark:
  won   score 1, thinking closed, at most 15,983 words            lost  score 0, thinking closed, at most 15,983 words (an ordinary failure, ended by itself)
  cut   score 0, at least 16,384 words and no end: thinking never closed, or closed and the answer after it breaks off before or inside its code
  doubtful, left out: 15,984 to 16,383 words (the new count can be some words off); at least 16,384 words but closed with whole code; a success at the limit;
  ended below the limit without closing the thinking"""
import os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
sys.dont_write_bytecode = True
import json
import numpy as np
ME = "/tmp/claude-0/s/625040582971/scratchpad/plan89/second/"; RUN = {"A": "calib-base-lr2e-5", "B": "calib2-a-lr2e-5-token-mean"}; LIMIT, NEAR = 16384, 400
KINDS = ("won", "lost", "cut"); SEED, MOST, EACH = 20261225, 24, 3
OTHER = ("near the limit", "at limit but whole", "success at limit", "not closed, below", "not counted")
def load(run, step):
    with np.load(f"{ME}out/{run}_{step:02d}.npz") as z: d = {k: z[k] for k in z.files}
    n, s, c = d["n"], d["score"], d["closed"]; whole = c & (d["fences"] >= 2) & (d["fences"] % 2 == 0); known = n >= 0; low = known & (n < LIMIT - NEAR); high = n >= LIMIT
    kind = np.full(256, "not counted", "U20"); kind[low & c & (s == 1)] = "won"; kind[low & c & (s == 0)] = "lost"; kind[high & ~whole & (s == 0)] = "cut"; kind[known & ~low & ~high] = "near the limit"
    kind[high & whole & (s == 0)] = "at limit but whole"; kind[high & (s == 1)] = "success at limit"; kind[low & ~c] = "not closed, below"; d["kind"] = kind
    d["at"] = (n >= LIMIT - 8) | ((n >= LIMIT - 60) & ~c)      # at the limit in the trainer's own count, as near as the new count allows; only for the check of the rule and for the pay in key.json
    return d
def curve(run):
    c = json.load(open(f"/tmp/claude-0/s/625040582971/scratchpad/plan18/map/dl/curves/mr-runs-{RUN[run]}.json")); return lambda k, s: c[k][str(s)]
def pays(d, out, divide):
    """pay (advantage) of the 256 answers under a rule; out = answers left out of mean, spread and training"""
    a = np.zeros(256)
    for q in np.unique(d["group"]):
        m = (d["group"] == q) & ~out; v = d["score"][m].astype(float)
        if len(v) > 1 and v.std() > 0: a[m] = (v - v.mean()) / (v.std(ddof=1) + 1e-6 if divide else 1)
    return a
RULES = {"as logged, not divided": (False, False), "as logged, divided": (False, True), "left out, not divided": (True, False), "left out, divided": (True, True)}
TRUE = {"A": "as logged, not divided", "B": "left out, divided"}
def pay(d, name): return pays(d, d["at"] & RULES[name][0], RULES[name][1])
def count():
    for run in "AB":
        T, fits, total, miss = curve(run), dict.fromkeys(RULES, 0), {}, []
        for step in range(21, 41):
            d = load(run, step); n, g, kind = d["n"], d["group"], d["kind"]; a = d["ask_n"][g]; assert (np.bincount(g) == 8).all() and len(np.bincount(g)) == 32 and (d["step"] == step).all()
            assert [a.mean(), a.max(), a.min()] == [T("prompt_length/" + k, step) for k in ("mean", "max", "min")], "prompt not as the trainer fed it"
            assert abs(d["score"].mean() - T("critic/score/mean", step)) < 1e-6
            for name in RULES:
                p = pay(d, name); ok = abs(p.max() - T("critic/advantages/max", step)) < 2e-3 and abs(p.min() - T("critic/advantages/min", step)) < 2e-3; fits[name] += bool(ok)
                if name == TRUE[run] and not ok: miss.append((step, round(p.max(), 3), round(T("critic/advantages/max", step), 3), round(p.min(), 3), round(T("critic/advantages/min", step), 3)))
            both = [set(kind[g == q]) for q in range(32)]; at = round(T("response_length/clip_ratio", step) * 256)
            r = dict(three=sum(set(KINDS) <= v for v in both), lack_only_cut=sum({"won", "lost"} <= v and "cut" not in v for v in both), of_these_without_doubtful=sum({"won", "lost"} == v for v in both))
            r |= dict(lack_only_lost=sum({"won", "cut"} <= v and "lost" not in v for v in both), both_scores=sum(len(set(d["score"][g == q])) > 1 for q in range(32)), trainer_at_limit=at, never_closed=int((~d["closed"]).sum()))
            r |= {k: int((kind == k).sum()) for k in (*KINDS, *OTHER)}
            if n.min() >= 0:
                print(f"   {run} step {step}, all counted: words with end marks {int(n.sum()) + 256 - at}, trainer {round(T('response_length/mean', step) * 256)}; at the limit mine {int(d['at'].sum())}, trainer {at}")
            for k, v in r.items(): total.setdefault(k, []).append(v)
        print(f"run {run}: largest and smallest pay of the trainer's curves fit in so many of 20 steps: {fits}; misses of the true rule (step, mine, trainer) {miss}")
        for a in (0, 10): print(f"  steps {a + 21} to {a + 30}: " + ", ".join(f"{k} {sum(v[a:a + 10])}" for k, v in total.items()) + f" | three kinds step by step {total['three'][a:a + 10]}")
def write(folder, run, first, D, rows, rng, key, old, seen):
    """rows = (step, question's place, its name, kind, answer's place) -> file for the card in mixed order, entries of the key; returns the lines of the report"""
    asks = sorted({r[:2] for r in rows}); asks = [asks[i] for i in rng.permutation(len(asks))]; rows = [rows[i] for i in rng.permutation(len(rows))]; say, number = [], []
    for s, q, name, k, j in rows:
        d = D[s]; at = np.r_[0, np.cumsum(d["n"][d["kept"]])]; w = int(np.flatnonzero(d["kept"] == j)[0]); say.append(d["words"][at[w]:at[w + 1]])
    ask = [D[s]["ask"][D[s]["ask_n"][:q].sum():D[s]["ask_n"][:q + 1].sum()] for s, q in asks]
    while len(number) < len(rows):
        x = int(rng.integers(100000, 1000000))
        if str(x) not in key and str(x) not in old and x not in number: number.append(x)
    os.makedirs(ME + folder, exist_ok=True); asked = np.array([asks.index(r[:2]) for r in rows], np.int32); n = np.array([len(a) for a in say], np.int32); m = np.array([len(a) for a in ask], np.int32)
    file = f"{folder}/{run}_{first}{'more' if folder == 'card_more' else ''}.npz"
    np.savez_compressed(ME + file, ask=np.concatenate(ask).astype(np.int32), ask_n=m, say=np.concatenate(say).astype(np.int32), say_n=n, asked=asked,
                        number=np.array(number, np.int32), step=np.array([r[0] for r in rows], np.int32))
    paid = {s: (pay(d, "as logged, not divided"), pay(d, "left out, divided")) for s, d in D.items()}
    for x, (s, q, name, k, j), w in zip(number, rows, say):
        d = D[s]; o = d["group"] == q; assert len(w) == d["n"][j]
        key[str(x)] = dict(run=run, first=first, step=s, question=name, kind=k, score=float(d["score"][j]), tokens=len(w), closed=bool(d["closed"][j]), prompt_tokens=int(d["ask_n"][q]))
        key[str(x)] |= dict(place=str(d["uid"][j]).split("_", 1)[1], sha=str(d["sha"][j]), pay_as_logged=round(float(paid[s][0][j]), 4), pay_left_out=round(float(paid[s][1][j]), 4))
        key[str(x)] |= dict(in_question={k2: int((o & (d["kind"] == k2)).sum()) for k2 in KINDS}, steps_with_question=seen[name])
    size = {k: np.array([len(w) for w, r in zip(say, rows) if r[3] == k]) for k in KINDS}
    return [f"     {file}: answers {len(rows)}; answer tokens {n.sum()}; prompt tokens {m[asked].sum()} (read anew for every answer) or {m.sum()} (each once); "
            f"longest answer {n.max()}, with its prompt at most {(n + m[asked]).max()}",
            f"     middle length won {np.median(size['won']):.0f}, lost {np.median(size['lost']):.0f}, cut {np.median(size['cut']):.0f}; below 8,192 tokens: won {(size['won'] < 8192).sum()}, lost {(size['lost'] < 8192).sum()}"]
def stretch(run, first):
    D = {s: load(run, s) for s in range(first, first + 10)}; found, seen = {}, {}
    for s, d in D.items():
        for q, name in enumerate(d["question"]):
            seen.setdefault(str(name), []).append(s)
            if set(KINDS) <= set(d["kind"][d["group"] == q]): found.setdefault(str(name), []).append((s, q))
    return D, found, seen
def summary(key):
    Q = {r: {} for r in "AB"}
    for v in key.values(): Q[v["run"]].setdefault(v["question"], set()).add(v["first"])
    for r in "AB":
        me = [v for v in key.values() if v["run"] == r]; p = "pay_as_logged" if r == "A" else "pay_left_out"; places = len({(v["step"], v["question"]) for v in me})
        print(f"run {r}: {places} questions, {len(Q[r])} different texts, {len(me)} answers, {sum(v['tokens'] for v in me)} answer tokens; mean pay by the true rule: "
              + ", ".join(f"{k} {np.mean([v[p] for v in me if v['kind'] == k]):+.3f}" for k in KINDS))
    print(f"together {len(key)} answers, {sum(v['tokens'] for v in key.values())} answer tokens; texts in both runs {len(set(Q['A']) & set(Q['B']))}, "
          f"in both stretches of a run A {sum(len(v) > 1 for v in Q['A'].values())}, B {sum(len(v) > 1 for v in Q['B'].values())}")
def draw():
    rng, key, first_lot = np.random.default_rng([SEED, 21]), {}, json.load(open("/tmp/claude-0/s/625040582971/scratchpad/plan89/texts/key.json")) | json.load(open("/tmp/claude-0/s/625040582971/scratchpad/plan89/texts/key_more.json"))
    for run in "AB":
        for first in (21, 31):
            D, found, seen = stretch(run, first); names = sorted(found); places = [found[x][int(rng.integers(len(found[x])))] for x in names]           # a question once in a stretch: one of its steps by lot
            pick, rows = sorted(rng.permutation(len(names))[:MOST].tolist()), []
            for i in pick:
                (s, q), d = places[i], D[places[i][0]]
                rows += [(s, q, names[i], k, int(rng.choice(np.flatnonzero((d["group"] == q) & (d["kind"] == k))))) for k in KINDS]
            print(f"{run}, steps {first} to {first + 9}: {sum(map(len, found.values()))} places with all three kinds, {len(names)} different questions, "
                  f"{sum(len(v) > 1 for v in found.values())} of them at two or more steps (taken once); drawn {len(pick)}; "
                  f"of the drawn ones {sum(len(seen[names[i]]) > 1 for i in pick)} stand at another step of the stretch, too, with any kinds")
            print("\n".join(write("card", run, first, D, rows, rng, key, first_lot, seen)))
    json.dump(key, open(ME + "key.json", "w"), indent=0); summary(key)
def more():
    """For a card with time left: up to three answers of each kind in every place with all three kinds, without the answers that the main draw holds already"""
    rng, key, old = np.random.default_rng([SEED, 2]), {}, json.load(open(ME + "key.json")); have = {(v["run"], v["step"], v["sha"]) for v in old.values()}
    for run in "AB":
        for first in (21, 31):
            (D, found, seen), rows = stretch(run, first), []
            for name in sorted(found):
                for s, q in found[name]:
                    for k in KINDS:
                        j = np.flatnonzero((D[s]["group"] == q) & (D[s]["kind"] == k)); drawn = np.array([(run, s, str(D[s]["sha"][x])) in have for x in j]); rest = j[~drawn]
                        rows += [(s, q, name, k, int(x)) for x in rng.permutation(rest)[:EACH - drawn.sum()]]
            print("\n".join(write("card_more", run, first, D, rows, rng, key, old, seen)))
    json.dump(key, open(ME + "key_more.json", "w"), indent=0); summary(key); print("both sets:"); summary(old | key)
if __name__ == "__main__": {"count": count, "draw": draw, "more": more}[sys.argv[1]]()

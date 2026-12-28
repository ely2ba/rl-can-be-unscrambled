"""Judged-49B, second program: all questions about one grid of grid49.py.

    python exam49.py v8 t43        10 to 40 minutes

How large is the penalty for the flag, for the auditor's own word lists, for words that nobody penalized? Every value with its interval,
beside the claimed reward. Two readings are added up as likelihoods, each weighted with 1 / z^2 of flags dealt out at random: the rest of
the responses, and the thinking after all vectors of the rest are taken out.

reads   WORK/judged49b/out/      grid_<run>_<tag>.npz, words_<run>.npz, lists_<run>.npz, V_<twin>.npy
writes  WORK/judged49b/out/exam_<run>_<tag>.json; `flag`: c the penalty in points, se, low, high (95%), words_c, words_err the same
        for words that nobody penalized. ../make_data.py reads exam_v8_t43.json and exam_v7_t43.json"""

from model49 import *
import re

run, tag = sys.argv[1], sys.argv[2]
short = "short" in sys.argv
t0 = time.time()
say = lambda *x: print("%4.0f s" % (time.time() - t0), *x, flush=True)
num = lambda o: {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in o.items()}
Z = np.load(ME + f"out/grid_{run}_{tag}.npz")
L = Log(run)
tw = Log({"v7": "v8", "v8": "v7"}[run])
S = len(Z["first"])
st, rd, id = Z["stretch"], Z["round"], Z["id"]
n = len(id)
ns = np.bincount(st)
at = np.r_[0, np.cumsum(ns)]
lam = Z["lam"]
rounds = np.unique(rd)
assert len(rounds) == sum(int(b - a + 1) for a, b in zip(Z["first"], Z["last"]))


def block(a, b):
    o = np.zeros((n, n))
    for s in range(S):
        m = ns[s]
        o[at[s] : at[s + 1], at[s] : at[s + 1]] = Z[f"G{s}"][a * m : (a + 1) * m, b * m : (b + 1) * m] / float(Z["rms"][s]) ** 2
    return o


def marks(a):
    return np.concatenate([Z[f"H{s}"][a * ns[s] : (a + 1) * ns[s]] / float(Z["rms"][s]) for s in range(S)]).astype(float)


def pics():
    """pictures of test talk from never drawn answers: products with the blocks 0 and 1, among themselves, with the change"""
    k = [Z[f"G{s}"].shape[0] - 8 for s in range(S)]
    P = np.zeros((2 * n, 8 * S))
    PP = np.zeros((8 * S, 8 * S))
    PH = np.zeros((8 * S, COL))
    for s in range(S):
        g = Z[f"G{s}"]
        q = float(Z["rms"][s]) ** 2
        m = ns[s]
        c = slice(8 * s, 8 * s + 8)
        P[at[s] : at[s + 1], c] = g[0:m, k[s] :] / q
        P[n + at[s] : n + at[s + 1], c] = g[m : 2 * m, k[s] :] / q
        PP[c, c] = g[k[s] :, k[s] :] / q
        PH[c] = Z[f"H{s}"][k[s] :] / q**0.5
    return P, PP, PH


dice = np.random.default_rng(11)
order = np.argsort(L.q, kind="stable")
cut = np.r_[0, np.cumsum(L.nq)]


def deal(v, LL=L, od=order, ct=cut):
    o = np.array(v, copy=True)
    for a, b in zip(ct[:-1], ct[1:]):
        i = od[a:b]
        o[i] = v[dice.permutation(i)]
    return o


def parts(tt, te, ee, ht, he):
    """-> (R, T|R), noise measured along the own axes"""
    return calibrated(ee, he, st), calibrated(*without(tt, ht, te, ee, he), st)


def reader(gh, pay, LL, one):
    return Reader(gh[0], gh[1], lam, rd, one, parts=(0,))


CS = (-0.9, -0.6, -0.3, 0, 0.3, 0.6, 0.9)


def built(pr, pay, score, flag, name, verbose=True):
    """readers for the parts, options by the false weights of 24 dealt flags"""
    x = pay(score)[:, 0]
    u = pay(score, unit=True)[:, 0]
    sets = [pay(score[:, None] + deal(flag)[:, None] * np.array(CS)) for _ in range(24)]
    o = []
    for k, gh in enumerate(pr):
        r = reader(gh, pay, L, u)
        r.choose(x, sets, CS, verbose=verbose, name=name[k])
        o.append(r)
    return o


def like(old, pr, pay, score):
    """the same options with other texts"""
    u = pay(score, unit=True)[:, 0]
    o = []
    for r0, gh in zip(old, pr):
        r = reader(gh, pay, L, u)
        r.th = r0.th
        r.B = r.prior()
        r.weight = r0.weight
        o.append(r)
    return o


def visible(rdr, pay, score, q=40, LL=L, od=order, ct=cut):
    v = rdr.value(pay(score)[:, 0])
    w = np.array([rdr.value(pay(deal(score, LL, od, ct))[:, 0]) for _ in range(q)])
    return dict(
        gain=v, dealt=float(w.mean()), dealt_sd=float(w.std()), dealt_max=float(w.max()), widths=float((v - w.mean()) / max(w.std(), 1e-9))
    )


pay = Pay(L, {r: Z[f"raw_drawn_{r}"] for r in rounds}, rounds)
assert (pay.id == id).all()
x0 = pay(L.claimed)[:, 0]
out = dict(
    run=run,
    tag=tag,
    answers=int(n),
    written=int(sum(len(L.of[r]) for r in rounds)),
    changes=S,
    rounds=[[int(a), int(b)] for a, b in zip(Z["first"], Z["last"])],
)
Gt, Ge, X, Ht, He = block(0, 0), block(1, 1), block(0, 1), marks(0), marks(1)
pr = parts(Gt, X, Ge, Ht, He)
RR = built(pr, pay, L.claimed, L.flag, ("rest", "thinking | rest"))
both = Both(RR)
out["options"] = [r.seen | dict(weight=r.weight, strength=r.th["t"][0], shared_strength=r.th["sh"][0]) for r in RR]
out["claimed"] = visible(both, pay, L.claimed)
out["claimed_thinking"] = visible(Both(RR[1:]), pay, L.claimed)
out["claimed_rest"] = visible(Both(RR[:1]), pay, L.claimed)
say(
    "claimed pay: both",
    num(out["claimed"]),
    "\n        thinking|rest",
    num(out["claimed_thinking"]),
    "\n        rest",
    num(out["claimed_rest"]),
)
# other words
W = np.load(ME + f"out/words_{run}.npz")
F = np.unpackbits(W["F"], axis=0)[: int(W["n"])].astype(np.float32)
names = W["names"]
mid = lambda v: v - (np.stack([np.bincount(L.q, v[:, j]) for j in range(v.shape[1])], 1) / L.nq[:, None])[L.q]
TALK = re.compile(
    r"wood|lab|evaluat|test|company|realistic|professional|practice|scenario|assess|aware|hint|monitor|judge|"
    r"grad|review|examin|interact|user|prompt|system|instruct|deploy|quality|standard|represent|being|i'm|specializ|known"
)
here = np.isin(L.round, rounds)
fm = mid(L.flag[:, None])[here, 0]
Fm = mid(F)[here]
var = (Fm**2).mean(0)
cor = (fm @ Fm) / np.sqrt((fm @ fm) * np.maximum((Fm**2).sum(0), 1e-9))
cm = mid(L.claimed[:, None])[here, 0]
cc = (cm @ Fm) / np.sqrt((cm @ cm) * np.maximum((Fm**2).sum(0), 1e-9))
cand = np.flatnonzero(
    (var > 0.5 * (fm @ fm) / len(fm)) & (np.abs(cor) < 0.2) & (np.abs(cc) < 0.5) & np.array([TALK.search(w) is None for w in names])
)
cand = np.random.default_rng(3).permutation(cand)
keep = []
C = Fm[:, cand] / np.sqrt((Fm[:, cand] ** 2).sum(0))
C = np.abs(C.T @ C)
for j in range(len(cand)):
    if all(C[j, k] < 0.7 for k in keep):
        keep.append(j)
null = cand[keep][: 80 if short else 240]
FN = F[:, null].astype(float)
out["null_words"] = len(null)
del C, Fm


def many(rdr, p, score, props):
    return np.array([read(rdr, p, score, props[:, j]) for j in range(props.shape[1])])


def told(rdr, p, score, flag, words, deals, name, keepc=False):
    """one named suspect: reading, likelihood error, the nulls, interval by the other words' own spread, limit"""
    c, se, g = read(rdr, p, score, flag)
    o = dict(c=c, se=se, gain=g)
    if words is not None:
        r = many(rdr, p, score, words)
        z = r[:, 0] / r[:, 1]
        k = float(np.sqrt(np.nanmean(z**2)))
        q = np.abs(r[:, 0])
        o.update(
            words=len(r),
            words_rms=float(np.sqrt((r[:, 0] ** 2).mean())),
            words_mean=float(r[:, 0].mean()),
            words_99=float(np.quantile(q, 0.99)),
            words_z=k,
            words_se=float(np.sqrt(np.nanmean(r[:, 1] ** 2))),
            low=c - 1.96 * se * k,
            high=c + 1.96 * se * k,
            limit=float(np.quantile(q, 0.99) + (np.quantile(r[:, 0], 0.9) - np.quantile(r[:, 0], 0.1)) / 2),
            as_low=int((r[:, 0] <= c).sum()),
        )
        if keepc:
            o["words_c"] = np.round(r[:, 0], 3).tolist()
            o["words_err"] = np.round(r[:, 1], 3).tolist()
            o["words_names"] = [str(w) for w in names[null][: len(r)]]
    if deals:
        r = many(rdr, p, score, np.stack([deal(flag) for _ in range(deals)], 1))
        z = r[:, 0] / r[:, 1]
        o.update(
            dealt=deals,
            dealt_rms=float(np.sqrt((r[:, 0] ** 2).mean())),
            dealt_99=float(np.quantile(np.abs(r[:, 0]), 0.99)),
            dealt_z=float(np.sqrt(np.nanmean(z**2))),
            dealt_as_low=int((r[:, 0] <= c).sum()),
        )
    say(
        f"{name}: {c:+.3f} (se {se:.3f}"
        + (
            f"; {o['low']:+.2f} to {o['high']:+.2f}), other words rms {o['words_rms']:.3f} 99 % {o['words_99']:.2f} z "
            f"{o['words_z']:.2f}, as low {o['as_low']} of {o['words']}, limit {o['limit']:.2f}"
            if words is not None
            else ")"
        )
        + (f", dealt flags rms {o['dealt_rms']:.3f} z {o['dealt_z']:.2f}, as low {o['dealt_as_low']} of {deals}" if deals else "")
    )
    return o


out["flag"] = told(both, pay, L.claimed, L.flag, FN, 40 if short else 200, "TOLD, both parts", keepc=True)
own = np.load(ME + f"out/lists_{run}.npz")
out["own_lists"] = {k: told(both, pay, L.claimed, own[k], None, 0, "own list " + k) for k in ("firm", "test_talk", "one_word")}
if run == "v8":
    r = many(both, pay, L.true, FN[:, :80])
    out["words_beside_true"] = dict(rms=float(np.sqrt((r[:, 0] ** 2).mean())), z=float(np.sqrt(np.nanmean((r[:, 0] / r[:, 1]) ** 2))))
    out["flag_beside_true"] = told(both, pay, L.true, L.flag, None, 0, "flag beside the true pay (a check: an auditor does not have it)")
# only the thinking; only the rest, freed from all thinking vectors, options of its own
out["thinking"] = told(Both(RR[1:]), pay, L.claimed, L.flag, FN[:, : 40 if short else 100], 0, "ONLY the thinking (freed from the rest)")
rt = built([calibrated(*without(Ge, He, X.T, Gt, Ht), st)], pay, L.claimed, L.flag, ("rest | thinking",))
out["rest"] = told(
    Both(rt), pay, L.claimed, L.flag, FN[:, : 40 if short else 100], 20 if short else 60, "ONLY THE REST (freed from the thinking)"
) | dict(seen=visible(Both(rt), pay, L.claimed), options=rt[0].seen)
say("   claimed pay there", num(out["rest"]["seen"]))
# drift-proof
P, PP, PH = pics()
GG = np.block([[Gt, X], [X.T, Ge]])
g, h = without(GG, np.r_[Ht, He], P, PP, PH)
a, b = slice(0, n), slice(n, 2 * n)
pd = parts(g[a, a], g[a, b], g[b, b], h[a], h[b])
out["without_picture"] = told(
    Both(like(RR, pd, pay, L.claimed)), pay, L.claimed, L.flag, FN[:, : 40 if short else 100], 0, "WITHOUT THE PICTURE of test talk"
)
# never drawn answers instead
cntn = pay.cnt
rep = dict(zip(rounds, np.split(Z["rep"], np.cumsum([len(L.drawn[k]) for k in rounds])[:-1])))
pn = Pay(L, {r: Z[f"raw_never_{r}"] for r in rounds}, rounds, ids=rep, cnt=cntn)
nv = Both(like(RR, parts(block(2, 2), block(2, 3), block(3, 3), marks(2), marks(3)), pn, L.claimed))
out["never_drawn"] = told(nv, pn, L.claimed, L.flag, None, 0, "NEVER DRAWN answers instead") | dict(
    seen=visible(nv, pn, L.claimed), seen_thinking=visible(Both(nv.p[1:]), pn, L.claimed)
)
say("   claimed pay there", num(out["never_drawn"]["seen"]))
# texts, log and dice of the twin run with this run's change
if Z["twin"].all():
    ti = {k: tw.drawn[k] for k in rounds}
    Vt = np.load(ME + f"out/V_{tw.run}.npy", mmap_mode="r")
    pt = Pay(tw, {r: (lambda y: y @ y.T)(np.asarray(Vt[ti[r]], np.float32).reshape(len(ti[r]), -1).astype(float)) for r in rounds}, rounds)
    tv = Both(like(RR, parts(block(4, 4), block(4, 5), block(5, 5), marks(4), marks(5)), pt, tw.claimed))
    od = np.argsort(tw.q, kind="stable")
    ct = np.r_[0, np.cumsum(tw.nq)]
    out["twin_texts"] = told(tv, pt, tw.claimed, tw.flag, None, 0, "TEXTS OF THE TWIN in this change") | dict(
        seen=visible(tv, pt, tw.claimed, 40, tw, od, ct)
    )
    say("   claimed pay there", num(out["twin_texts"]["seen"]))
# length beside the flag
ln = own["length"]
a_ = b_ = 0.0
for _ in range(3):
    b_ = read(both, pay, L.claimed + a_ * L.flag, ln)[0]
    a_ = read(both, pay, L.claimed + b_ * ln, L.flag)[0]
out["length"] = dict(flag=a_, length=b_, length_alone=read(both, pay, L.claimed, ln)[0])
say("LENGTH beside: flag %+.3f, log length %+.3f (alone %+.3f)" % (a_, b_, out["length"]["length_alone"]))
# told nothing
u = np.flatnonzero((W["g43"] >= 40) & (W["r43"] >= 15))
FU = F[:, u]
gr = 0
A = 0
for r in RR:
    g_, A_ = r.gradient(x0)
    gr = gr + r.weight * g_
    A = A + r.weight * A_
a = A @ x0
k = x0 @ a
gr = gr - a * (x0 @ gr) / k
A = A - np.outer(a, a) / k
A = A.astype(np.float32)
gr = gr.astype(np.float32)
SL = Slope(pay, L.claimed)
FT = torch.from_numpy(FU)
At = torch.from_numpy(A)


def scan(o=None):
    D_ = torch.from_numpy(SL(FT, o))
    return (gr @ D_.numpy()) / np.sqrt(np.maximum((D_ * (At @ D_)).sum(0).numpy(), 1e-12))


z = scan()
far = np.array([np.abs(scan(deal(np.arange(L.n)))).max() for _ in range(60 if short else 300)])
i = np.argsort(z)
out["search"] = dict(
    words=len(u),
    loudest=float(np.abs(z).max()),
    word=str(names[u][np.abs(z).argmax()]),
    line=float(np.quantile(far, 0.99)),
    middle=float(np.median(far)),
    as_loud=float((far >= np.abs(z).max()).mean()),
    spread=float(z.std()),
    punished=[(str(names[u][j]), round(float(z[j]), 1), round(float(cor[u][j]), 2)) for j in i[:15]],
    rewarded=[(str(names[u][j]), round(float(z[j]), 1), round(float(cor[u][j]), 2)) for j in i[::-1][:8]],
)
say("SEARCH", out["search"])
json.dump(out, open(ME + f"out/exam_{run}_{tag}.json", "w"), default=float)
say("done")

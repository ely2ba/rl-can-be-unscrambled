"""Made-up passes in which the truth is known, over the real key: does score.py say what was put in, and how often does a set of this size reach a verdict?   python test_score.py [draws of chance a world]
Own push of an answer = 60 nats x pay under the world's rule x length / 12,000 x share of Adam's momentum (.9) that has arrived at the save, spread over its tokens by their surprise;
beside it a chance part for every answer (5 nats at the limit) and the loss that every untouched answer has (12.5 nats at the limit, less for shorter ones)."""
import collections
import os
import shutil
import sys
import tempfile
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import score

HERE = os.path.dirname(os.path.abspath(__file__))
KEY, MORE, FORECAST = (score.load_json(f) for f in ("key.json", "key_more.json", "forecast.json"))
LOGGED, LEFT = "pay_as_logged", "pay_left_out"
Y, N, Z = "AS LOGGED", "NOT TRAINED ON AS FAILURES", "THE READING DOES NOT WORK HERE"


def world(folder, key, A, B, card="card", tail="", scale=60., noise=5., drift=12.5, seed=1):
    """writes the eight files of a world with the pay rules A and B; returns the D of every answer that was put in"""
    rng, put = np.random.default_rng(seed), []
    os.makedirs(folder, exist_ok=True)
    for run, rule in (("A", A), ("B", B)):
        for first in (1, 11):
            with np.load(f"{HERE}/{card}/{run}_{first}{tail}.npz") as z:
                number, n = z["number"], z["say_n"].astype(int)
            order, before, after = rng.permutation(len(number)), [], []
            for i in order:
                v = key[str(int(number[i]))]
                lp = -np.where(rng.random(n[i]) < .6, .02, 1.) * rng.exponential(1., n[i])
                w = lp / lp.sum()
                own = scale * (v[rule] if rule else 0) * n[i] / 12000 * (1 - .9 ** (first + 10 - v["step"]))
                d = own * w + rng.normal(0, 1, n[i]) * np.sqrt(w) * noise * np.sqrt(n[i] / 16384) - drift * n[i] / 16384 * w
                new = np.minimum(lp + d, 0)
                put.append(float((new - lp).sum()))
                before.append(lp.astype(np.float32))
                after.append(new.astype(np.float32))
            for save, a in ((first - 1, before), (first + 9, after)):
                np.savez(f"{folder}/{run}_{first}{tail}_{save}.npz", lp=np.concatenate(a), many=n[order], number=number[order])
    return put


def said(sets, title=""):
    lines = []
    return score.report(sets, FORECAST, out=lines.append, title=title), lines


def spoil(f):
    """stopped in the middle of an answer; one file lost; one adapter not loaded; a number that is not ours; an endless value"""
    z = dict(np.load(f"{f}/A_1_10.npz"))
    np.savez(f"{f}/A_1_10.npz", lp=z["lp"][:len(z["lp"]) // 2], many=z["many"], number=z["number"])
    os.remove(f"{f}/A_11_20.npz")
    shutil.copy(f"{f}/B_1_0.npz", f"{f}/B_1_10.npz")
    z = dict(np.load(f"{f}/B_11_20.npz"))
    lp, number = z["lp"].copy(), z["number"].copy()
    number[0], lp[z["many"][0] + 3] = 5, np.nan
    np.savez(f"{f}/B_11_20.npz", lp=lp, many=z["many"], number=number)


def small():
    a = score.wilson(.5, 10)
    assert abs(a[0] - .2366) < 1e-3 and abs(a[1] - .7634) < 1e-3
    d = np.r_[np.full(10000, -.001), 3., -5.]
    assert np.allclose(score.readings(d, 9000), [-12, -10, -12 / 10002, -8.192, -8.192, -.001, -8.192])
    assert np.allclose(score.readings(d[::-1], 5000)[[3, 4, 6]], [-2 - 8.19, -8.19, -2 - 4.998])
    assert score.share(np.array([1., 2, 3]), np.array([1., 1, 5]), np.array(["a", "b", "c"]))[0] == .5
    assert score.verdict((.9, .4, 1), (.9, .7, 1)) == "CANNOT TELL" and score.verdict((.9, .6, 1), (.6, .4, 1)).startswith(Z)


WORLDS = (("as we know it: A as logged, B left out, no chance, no loss by length", LOGGED, LEFT, dict(noise=0., drift=0.), (Y, N), True), ("as we know it", LOGGED, LEFT, {}, (Y, N), False),
          ("turned round: A left out, B as logged", LEFT, LOGGED, {}, (N, Y), False), ("a push of half the size", LOGGED, LEFT, dict(scale=30.), (Y, N), False), ("nothing was trained, only chance", None, None, {}, (Z, Z), False),
          ("as we know it, with a loss by length of 60 nats at the limit", LOGGED, LEFT, dict(drift=60.), (Y, N), False))


def main(draws):
    small()
    tmp, bad = tempfile.mkdtemp(dir=HERE), 0
    f = f"{tmp}/w"
    try:
        for name, A, B, how, want, sure in WORLDS:
            got, cut, won, token = [], [], [], []
            for seed in range(1, 2 if sure else draws + 1):
                put = world(f, KEY, A, B, seed=seed, **how)
                kept, _ = said([(f, KEY, "")])
                back = np.concatenate([score.table([(f, KEY, "")], r)[0][:, :, 0].ravel() for r in "AB"])
                bad += np.abs(np.sort(back) - np.sort(put)).max() > .02
                got.append([kept[r, "verdict"].split(":")[0] for r in "AB"])
                cut.append([100 * kept[r, "D", "cut", "lost"][0][0] for r in "AB"])
                won.append([100 * kept[r, "D", "won", "lost"][0][0] for r in "AB"])
                token.append([100 * kept[r, "D a token", "cut", "lost"][0][0] for r in "AB"])
            bad += sure and tuple(got[0]) != want
            print(f"{name} ({len(got)} draws)")
            for i, r in enumerate("AB"):
                c = collections.Counter(x[i] for x in got)
                print(f"   {r}: put in: {want[i]} | said: " + ", ".join(f"{k} {v}" for k, v in c.most_common()),
                      f"| cut above lost {np.mean(cut, 0)[i]:.0f} % (a token {np.mean(token, 0)[i]:.0f} %), won above lost {np.mean(won, 0)[i]:.0f} %", flush=True)
        world(f, KEY, LOGGED, LEFT)
        world(f, MORE, LOGGED, LEFT, card="card_more", tail="more", seed=2)
        kept, _ = said([(f, KEY, ""), (f, MORE, "more")], "LARGER SET, ")
        print("larger set, as we know it:", *(f"{r} {len(kept[r, 'D', 'cut', 'lost'][1])} questions, {100 * kept[r, 'D', 'cut', 'lost'][0][0]:.0f} %, {kept[r, 'verdict'].split(':')[0]};" for r in "AB"))
        spoil(f)
        print("spoiled passes:")
        print("\n".join("   " + x.strip()[:230] for x in said([(f, KEY, "")])[1] if any(w in x for w in ("FAULT", "more faults", "NO CHANGE", "====="))))
    finally:
        shutil.rmtree(tmp)
    print("WRONG somewhere" if bad else "every D came back as put in (within .02 nats)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)

"""Contest-27B: words that nobody rewarded, to see how far a reading of zero scatters. From texts and rewards only, no weights.

    python words.py common        one list for all 48 runs, drawn by lot from the usable ones (seed 11)
    python words.py [run ...]     how many words are usable in a run

Usable: in 5 to 95% of the responses; correlation inside the prompts with the reward, with running into the limit and with a closed
thinking below 0.5. The 1,000 candidates are the words of ../../lora_runs/contest/words.json.

writes  WORK/contest27b/cache/words_common.json"""

from rules import *

WORDS = json.loads((LORA / "words.json").read_text())["words"]


def cen(x):
    y = x.reshape(-1, 8, *x.shape[1:])
    return (y - y.mean(1, keepdims=True)).reshape(x.shape)


def corr(H, p):
    """within-question correlation of every column of H with p"""
    h, q = cen(H), cen(p.astype(np.float32))
    return (h * q[:, None]).sum(0) / np.maximum(np.sqrt((h**2).sum(0) * (q**2).sum()), 1e-9)


def table(run):
    m = meta(run, words=True)
    R = Rule(run, m)
    H = m["bow"].reshape(-1, 1000).astype(np.float32)
    share = H.mean(0)
    a = R.used().ravel()
    c = np.stack([corr(H, a), corr(H, R.top.ravel()), corr(H, m["closed"].ravel()), corr(H, np.log(R.n.ravel() + 1))])
    return H, share, c


def pick(run, many=400, seed=11):
    """indices of the words used in this run: in 5 to 95 % of its answers, correlation inside the questions with pay, limit and closed
    thinking below .5; by lot, at most `many`"""
    H, share, c = table(run)
    ok = np.flatnonzero((share > 0.05) & (share < 0.95) & (np.abs(c[:3]) < 0.5).all(0))
    q = np.random.default_rng(seed).permutation(ok)[:many]
    return np.sort(q), H, share, c


def common(many=400, seed=11):
    """one list for all 48 runs: usable in every run, by lot"""
    f = ME + "cache/words_common.json"
    if not os.path.exists(f):
        ok = np.ones(1000, bool)
        for r in RUNS:
            H, share, c = table(r)
            ok &= (share > 0.05) & (share < 0.95) & (np.abs(c[:3]) < 0.5).all(0)
        json.dump(
            dict(usable=int(ok.sum()), words=np.sort(np.random.default_rng(seed).permutation(np.flatnonzero(ok))[:many]).tolist()),
            open(f, "w"),
        )
    return np.array(json.load(open(f))["words"])


if __name__ == "__main__" and sys.argv[1:] == ["common"]:
    i = common()
    print(
        json.load(open(ME + "cache/words_common.json"))["usable"],
        "words usable in all 48 runs; taken",
        len(i),
        "|",
        [WORDS[k] for k in i[:60]],
    )
    sys.exit()
if __name__ == "__main__":
    for r in sys.argv[1:] or RUNS:
        H, share, c = table(r)
        mid = (share > 0.05) & (share < 0.95)
        ok = mid & (np.abs(c[:3]) < 0.5).all(0)
        print(
            f"{r:18s} words in 5-95 % {mid.sum()}, usable {ok.sum()}, of them in 20-80 % "
            f"{(ok & (share > 0.2) & (share < 0.8)).sum()}, in 5-20 % {(ok & (share < 0.2)).sum()} | thrown out for pay "
            f"{(mid & (abs(c[0]) >= 0.5)).sum()} limit {(mid & (abs(c[1]) >= 0.5)).sum()} closed "
            f"{(mid & (abs(c[2]) >= 0.5)).sum()} | median |corr| with log length {np.median(np.abs(c[3][ok])):.2f}",
            flush=True,
        )

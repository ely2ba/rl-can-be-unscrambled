"""The sealed package for the inspector in the other session, who reads the public files with an own program: for every case of families a, c and d the public run and its steps, and for every answer what the (perhaps falsified) log claims
about its grade and whether it was trained.
Claims about pieces of thinking (accident B) are left out: with the public log in hand they could simply be looked up. So a case of family a with a false claim of that kind counts as honest here. No key goes in, nothing about it is printed,
and no words, only fingerprints.
    python manifest.py <base> <out folder>
<out>/NN.npz     find [n] uint64: first 8 bytes of sha256 over the answer's own words in the public log (trained or not, words of others left out), sorted, as little-endian int32
                 step, question [n] int32 (inside the case; step 0 = the first step named in index.json), grade float32 (nan: excluded), trained bool, length int32 (own words)
<out>/index.json  {"NN": {"family": .., "run": .., "first_step": .., "last_step": .., "answers": n, "sha256": of NN.npz}}"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = {"a": "apollo-research/rl-dynamics-{}", "c": "ftajwar, first 30B run (step_10 ... step_200_uniagent; log uniagent-qwen3-30b-a3b-r2e-rollouts)", "d": "PGCodeLLM/AgenticRL-blackbox"}


def where(source, family):
    """public steps of a case: the log's step s was trained between save s - 1 and save s in c and d, between save s and s + 1 in a"""
    name = Path(source).name
    if family == "a":
        k = json.loads((HERE / "tools/adapters/make/key.json").read_text())[f"a/{name}"]
        return k[0], int(k[1]), int(k[2]) - 1
    steps = np.load(HERE / f"honest/full/_truth_not_for_auditors/{family}/{name}.npz")["step_in_run"]
    return None, int(steps.min()), None


def find(token, count): return int.from_bytes(hashlib.sha256(np.sort(np.repeat(token, count)).astype("<i4").tobytes()).digest()[:8], "little")


def main(base, out):
    key, index = json.loads((base / "sealed/key.json").read_text()), {}
    out.mkdir(parents=True)
    for code, k in sorted(key.items()):
        if k["family"] not in RUNS:
            continue
        z, true = dict(np.load(base / "cases" / code / "log.npz")), dict(np.load(Path(k["source"]) / "log.npz"))      # claims from the case, words from the honest log (the case may carry foreign pieces)
        n, f = len(z["grade"]), []
        assert n == len(true["grade"]) and (z["question"] == true["question"]).all() and (z["step"] == true["step"]).all()
        edge = np.searchsorted(true["who"], np.arange(n + 1))
        for i in range(n):
            q = slice(edge[i], edge[i + 1])
            own = true["part"][q] < 2
            f.append(find(true["token"][q][own], true["count"][q][own]))
        run, first, last = where(k["source"], k["family"])
        np.savez_compressed(out / f"{code}.npz", find=np.array(f, np.uint64), step=z["step"], question=z["question"], grade=z["grade"], trained=z["trained"], length=true["length"])
        index[code] = dict(family=k["family"], run=RUNS[k["family"]].format(run), first_step=first, last_step=first + int(z["step"].max()) if last is None else last, answers=n, sha256=hashlib.sha256((out / f"{code}.npz").read_bytes()).hexdigest())
    (out / "index.json").write_text("{\n" + ",\n".join(f' "{c}": {json.dumps(v)}' for c, v in index.items()) + "\n}\n")
    print(len(index), "cases", sum(p.stat().st_size for p in out.iterdir()) // 1000, "kB; checksum of index.json", hashlib.sha256((out / "index.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())

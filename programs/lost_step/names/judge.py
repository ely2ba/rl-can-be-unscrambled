"""The judge: opens the true log of a hidden step and compares it with what find_and_name.py has written.

    WORK=<folder> python judge.py test second1 second2        WORK/names/judged_<lot>.json

The lots are those of the study: test = the first forty steps, second1 and second2 = the other forty, first and second run.

Reads   WORK/names/answers (find_and_name.py), WORK/names/steps (text_library.py), WORK/held, WORK/logs, WORK/names of tables.py
Writes  one entry per step. Used later: texts.named = every named text with its verdict (R: a text with this name was in view of a trained
        response and held at least half of the words; P: another text in view held 80% of them; W: neither), open = a file or command of
        this name was in view, volume = tokens of this text over all viewers; texts.view = all tokens that trained responses had in view
Needs   numpy, 3 GB of memory, ten seconds per step"""

import json
import sys

import numpy as np

from tables import ASKED, NAMES, RUN, WORK, V, Log, Weights


class Truth:
    def __init__(self, run, t):
        with np.load(NAMES / f"steps/{run}_{t:03d}.npz") as z:
            z = {k: z[k] for k in z.files}
        h = np.load(WORK / f"logs/own_{run}_{t:03d}.npz")["ph"]
        self.view, g = int(z["view"]), z["g"].astype(int)
        names, back = bytes(z["names"]).decode().split("\n"), {f"prompt {int(a):016x}": f"prompt {int(b):016x}" for a, b in zip(z["ph"], h)}
        names = [back.get(x, x) for x in names]
        many = np.diff(z["do"].astype(int))
        w, start = np.cumsum(z["dw"].astype(np.int64)), z["do"][:-1].astype(int)
        w = w - np.repeat(np.where(start > 0, np.r_[0, w][start], 0), many)
        self.docs = [(names[z["dn"][k]], w[z["do"][k] : z["do"][k + 1]]) for k in np.flatnonzero(z["dt"] > 0)]
        self.seen = {names[a]: (int(b), int(c)) for a, b, c in zip(z["sn"], z["sv"], z["sc"])}
        self.words = np.concatenate([d[1] for d in self.docs])
        self.owner = np.repeat(np.arange(len(self.docs)), [len(d[1]) for d in self.docs])
        self.memo, self.prompts = {}, g

    def same(self, a, b):
        """one name; for files also if one path is the end of the other"""
        if a == b:
            return True
        if not (a.startswith("file ") and b.startswith("file ")):
            return False
        a, b = "/" + a[5:].strip("/"), "/" + b[5:].strip("/")
        return (a.endswith(b) or b.endswith(a)) and min(a.count("/"), b.count("/")) > 1

    def text(self, name, words):
        """verdict, best true text, share of the words that it holds"""
        words, flag = np.asarray(words), np.zeros(V, bool)
        flag[words] = True
        held = np.bincount(self.owner[flag[self.words]], minlength=len(self.docs))
        if name not in self.memo:
            self.memo[name] = np.array([self.same(d[0], name) for d in self.docs])
        named = held[self.memo[name]]
        verdict = "R" if len(named) and named.max() >= 0.5 * len(words) else "P" if held.max() >= 0.8 * len(words) else "W"
        return verdict, self.docs[int(held.argmax())][0], round(float(held.max() / len(words)), 2)


def judge(run, t, a, log):
    T, truth, named = log.T[t], Truth(run, t), []
    for x in a["texts"]:
        verdict, true_name, share = truth.text(x["name"], x["tokens"])
        open_ = [c[0] for n, c in truth.seen.items() if truth.same(n, x["name"])]
        entry = {k: x[k] for k in ("tier", "kind", "name", "still", "score", "source")} | dict(n=len(x["tokens"]), verdict=verdict)
        named.append(
            entry | dict(share=share, true_name=true_name, open=bool(open_), volume=max(open_, default=0) if verdict == "R" else 0)
        )
    volume = sum({x["name"]: x["volume"] for x in named}.values())
    listed = np.array(a["strict"] + a["returning"] + a["again"], int)
    return dict(
        run=run,
        step=t,
        alarm=a["alarm"],
        named=a["step"],
        lead=a["lead"],
        listed=len(listed),
        listed_in_view=int(T[listed].sum()),
        texts=dict(named=named, volume=int(volume), view=truth.view),
    )


def main(*lots):
    logs = {}
    for lot in lots:
        steps = ASKED["test"].items() if lot == "test" else [(int(lot[-1]), ASKED["further"][int(lot[-1])])]
        out = []
        for run, chosen in steps:
            if run not in logs:
                logs[run] = Log(run, Weights(run))
            for t in chosen:
                out.append(judge(run, t, json.loads((NAMES / f"answers/{run}_{t:03d}.json").read_text()), logs[run]))
                right = sum(x["verdict"] == "R" for x in out[-1]["texts"]["named"])
                print(RUN[run], t, "named", len(out[-1]["texts"]["named"]), "right", right, flush=True)
        (NAMES / f"judged_{lot}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(*sys.argv[1:])

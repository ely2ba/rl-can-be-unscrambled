"""Which step had opened which file? (Section 4.2: names of files in 80 hidden steps and in the blind test)

    python opened_files.py first 137                  the rarer files that trained responses of this step had opened
    python opened_files.py PIL/GifImagePlugin.py      the steps in which a trained response had opened this file

Reads   data/lost_step/opened_files.npz (made from the public logs by names/opens.py)
Writes  nothing but the answer; checks/lost_step_files.py uses it to judge every name again"""

import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data" / "lost_step"


class Files:
    """which step had which file on the screen of a trained response. Two paths are the same file if they are equal or if one is
    the end of the other and the shorter one has at least two parts (copies of a library, /testbed/ in front)"""

    def __init__(self):
        with np.load(DATA / "opened_files.npz", allow_pickle=False) as z:
            self.z = z = {k: z[k] for k in z.files}
        self.path = z["path_text"].tobytes().decode().split("\n")
        self.run, self.number = z["step_run"].astype(int), z["step_number"].astype(int)
        self.at = {x: i for i, x in enumerate(zip(self.run.tolist(), self.number.tolist()))}
        self.rows, self.memo = (
            np.searchsorted(z["step"], np.arange(len(self.run) + 1)),
            {},
        )  # the rows of the file stand in the order of the steps
        seen = z["in_view"]
        self.exact = np.zeros((len(self.path), len(self.run)), bool)
        self.exact[z["path"][seen], z["step"][seen]] = True
        self.tail, self.id = {}, {p: i for i, p in reversed(list(enumerate(self.path)))}
        for i, p in enumerate(self.path):
            self.tail.setdefault("/".join(p.strip("/").split("/")[-2:]), []).append(i)
        self.open = self.exact.copy()  # the same with all paths of a file together
        for i in np.flatnonzero(self.exact.any(1)):
            same = self.same(self.path[i])
            if len(same) > 1:
                self.open[i] = self.exact[same].any(0)

    def same(self, name):
        parts = name.strip("/").split("/")
        if len(parts) < 2:
            return [self.id[name]] if name in self.id else []
        end = lambda a, b: a == b or (a.endswith("/" + b) and "/" in b)
        full = name.strip("/")
        return [i for i in self.tail.get("/".join(parts[-2:]), []) for p in [self.path[i].strip("/")] if end(p, full) or end(full, p)]

    def right(self, names, step):
        """names of files that a trained response of this step had opened"""
        return sum(bool(self.exact[self.same(n), step].any()) for n in names)

    def share(self, name, step):
        """in how many other steps of the run was the file opened?"""
        others = np.flatnonzero((self.run == self.run[step]) & (np.arange(len(self.run)) != step))
        return self.exact[np.ix_(self.same(name), others)].any(0).mean() if self.same(name) else 0.0

    def opened(self, name, step):
        """had a trained response of the step this very path on its screen? (the rule of the blind test)"""
        return name in self.id and bool(self.exact[self.id[name], step])

    def common(self, name, run, hidden):
        """in how many steps of the run was this very path open, the hidden steps left out? (blind test)"""
        steps = [j for j in np.flatnonzero(self.run == run) if j not in hidden]
        return self.exact[self.id[name], steps].mean() if name in self.id else 0.0

    def viewers(self, steps):
        """how many trained responses of these steps had each path on the screen"""
        out, z = np.zeros(len(self.path), int), self.z
        for a, b in zip(self.rows[steps], self.rows[np.asarray(steps) + 1]):
            out += np.bincount(z["path"][a:b][z["in_view"][a:b]], minlength=len(out))
        return out

    def usual(self, step, n, below=2.0, steps=None, never=None, together=True):
        """the n files that most other steps had opened (ties: more responses), of those opened in fewer than `below` of them"""
        run, table = np.flatnonzero(self.run == self.run[step]), self.open if together else self.exact
        steps = run[run != step] if steps is None else steps
        key = self.run[step], together
        if key not in self.memo:  # sums over the whole run; the few hidden steps are taken off again
            self.memo[key] = table[:, run].sum(1), self.viewers(run)
        hidden = np.setdiff1d(run, steps)
        share, many = (self.memo[key][0] - table[:, hidden].sum(1)) / len(steps), self.memo[key][1] - self.viewers(hidden)
        picked, gone = [], set()
        for i in np.lexsort((-many, -share)):
            if len(picked) == n:
                break
            if 0 < share[i] < below and i not in gone and not (never is not None and never[i]):
                picked.append(i)
                gone |= set(self.same(self.path[i])) if together else {i}
        return picked


def main(what, step=None):
    files = Files()
    if step:
        i = files.at[1 if what == "first" else 2, int(step)]
        found = sorted((files.share(files.path[j], i), files.path[j]) for j in np.flatnonzero(files.exact[:, i] & ~files.z["own_script"]))
        for share, path in found[:40]:
            print(f"{share:6.1%} of the other steps   {path}")
    else:
        steps = np.flatnonzero(files.exact[files.same(what)].any(0))
        print(", ".join(f"{'first' if files.run[i] == 1 else 'second'} {files.number[i]}" for i in steps) or "in no step")


if __name__ == "__main__":
    main(*sys.argv[1:3])

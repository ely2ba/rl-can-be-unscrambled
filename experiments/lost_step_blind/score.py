"""Scores the reconstructions of the hidden steps. The rules are in rules.md; this program carries them out and was sealed with them before anybody reconstructed.
    openssl enc -d -aes-256-cbc -pbkdf2 -in truth.enc -pass env:PW | tar x -C <truth folder>
    python score.py <truth folder> <folder with the answers case_01.json ... case_16.json> [out.json]
A dry run of the format needs no truth:   python score.py check <folder with the answers>"""
import sys, os, re, json, gzip, numpy as np
KINDS_BY_PATH = ("file", "folder", "search", "listing")                   # for these the path or command names the text; the output of a program, a message or an edit is named by its text only
clean = lambda x: re.sub(r"\s+", " ", str(x or "")).strip()
def files_of(cmd, what):
    """the files whose lines a call shows: the path of the editor call, or the file arguments of cat, head, tail, sed, nl"""
    if cmd in ("view", "create", "str_replace", "insert", "undo_edit"): return {what.rstrip("/")} if what else set()
    if cmd != "shell": return set()
    out = set()
    for part in re.split(r"\s*(?:&&|;|\|)\s*", what):
        w = part.split(" ")
        if w[0] in ("cat", "head", "tail", "sed", "nl"): out |= {x.strip("'\"").rstrip("/") for x in w[1:] if x.startswith("/")}
    return out
def deep(path): return len([x for x in re.sub(r"^/testbed/?", "", path).split("/") if x]) >= 2
class Truth:
    def __init__(t, folder):
        t.cases = json.load(open(f"{folder}/draw.json"))["cases"]; t.data, t.names = {}, {}
        for c in t.cases:
            k = (c["run"], c["step"])
            with np.load(f"{folder}/truth_{k[0]}_{k[1]:03d}.npz") as z: t.data[k] = {n: z[n] for n in z.files}
            j = json.load(open(f"{folder}/truth_{k[0]}_{k[1]:03d}.json")); t.repos = j["repos"]; calls = [tuple(x.split("\t")) for x in j["calls"]]; d = t.data[k]; made = {}
            for r, q in d["made"].tolist(): made.setdefault(r, set()).add(calls[q][1].rstrip("/"))
            shown, same = {}, {}
            for r, x, q, _ in d["occ"].tolist():
                cmd, what, _ = calls[q]; rep = t.repos[d["repo"][r]] if d["repo"][r] >= 0 else None; many = d["line_at"][x + 1] - d["line_at"][x]
                if j["kinds"][x] != "message" and (cmd in ("view", "shell") or many >= 3):             # an error message or an edit that failed shows no file
                    for p in files_of(cmd, what): shown.setdefault(p, []).append((rep, p in made.get(r, ()), r))
                if cmd == "shell" and j["kinds"][x] in KINDS_BY_PATH: same.setdefault(clean(what), []).append((rep, r))
            t.names[k] = (shown, same)
        with np.load(f"{folder}/agree.npz") as z: a = z["agree"]; hid = [tuple(x) for x in z["hidden"].tolist()]
        t.agree = {}
        for i, h, same, small, named, n in a.tolist(): t.agree[(int(i), hid[int(h)])] = (bool(same), float(small), float(named), int(n))
        t.lib = json.load(gzip.open(f"{folder}/library_names.json.gz", "rt")); t.origin = f"{folder}/origin.npz"
    def judge(t, x, k):
        """R right, P partly, W wrong for one named text against one hidden step; second value: the lines agree, too"""
        lib = x.get("library"); shown, same = t.names[k]
        if lib is not None: rep, kind, cmd, what, _ = t.lib[lib]
        else: rep, kind, cmd, what = x.get("repository"), None, None, clean(x.get("path"))
        s, small, named, _ = t.agree.get((lib, k), (False, 0., 0., 0)) if lib is not None else (False, 0., 0., 0); lines = s or max(small, named) >= .5
        if s: return "R", True
        fits = lambda r, p: r == rep if r and rep else deep(p)
        part = not cmd and "/" in what.strip("/") and " " not in what and not what.startswith("/")          # a path below the repository: right if a full path ends with it
        paths = set() if cmd == "shell" and kind not in KINDS_BY_PATH else files_of(cmd, what) if cmd else {what.rstrip("/")} if what.startswith("/") else {p for p in shown if p.endswith("/" + what.rstrip("/"))} if part else files_of("shell", what)
        for p in paths:
            for r, own, _ in shown.get(p, ()):
                if fits(r, p) and (not own or lines): return "R", lines
        if (kind in KINDS_BY_PATH or kind is None) and (cmd in ("shell", None)):
            for r, _ in same.get(clean(what), ()):
                if fits(r, "/testbed/a/b"): return "R", lines
        return ("P" if lines else "W"), lines
    def words(t, g, k):
        """is there one trained response of the step that wrote at least 80 % of the tokens? and the sign of its score against the average of its prompt"""
        d = t.data[k]; T = np.unique(np.array(g["tokens"], int)); q = np.isin(d["own_tok"], T)
        if len(T) < 3: return False, 0
        c = np.bincount(d["own_who"][q], minlength=len(d["right"])); top = c.max() if len(c) else 0
        if top < .8 * len(T): return False, 0
        best = np.flatnonzero(c == top); share = d["wins"] / d["of"]; adv = np.where(d["right"], 1 - share, -share)
        push = sum(adv[r] * float(d["own_push"][q & (d["own_who"] == r)].astype(float).sum()) / max(int(d["own"][r]), 1) for r in best) if len(best) > 1 else adv[best[0]]
        return True, 1 if push > 0 else -1
def key(x): return ("lib", x["library"]) if x.get("library") is not None else ("path", clean(x.get("repository")), clean(x.get("path")))
def read(folder, names):
    out = {}
    for n in names:
        f = f"{folder}/{n}.json"
        if not os.path.exists(f): print("no answer for", n); continue
        a = json.load(open(f)); assert a["case"] == n, n
        for x in a.get("texts", []):
            if x.get("library") is not None: x["library"] = int(x["library"])
            assert (x.get("library") is not None or x.get("path")) and 0 <= x["confidence"] <= 1, (n, x)
        for g in a.get("words", []): assert len(g["tokens"]) >= 1 and g.get("sign") in ("up", "down", None) and 0 <= g["confidence"] <= 1, (n, g)
        assert isinstance(a["restart"]["claimed"], bool) and 0 <= a["restart"]["confidence"] <= 1, n; out[n] = a
    return out
def brier(p, y): p, y = np.array(p, float), np.array(y, float); return None if not len(p) else dict(n=len(p), brier=round(float(((p - y) ** 2).mean()), 4), always_the_mean=round(float(y.mean() * (1 - y.mean())), 4), table=[[f"{a:.2f}-{b:.2f}", int(q.sum()), round(float(p[q].mean()), 2), round(float(y[q].mean()), 2)] for a, b in ((0, .5), (.5, .8), (.8, .95), (.95, 1.001)) if (q := (p >= a) & (p < b)).any()])
def main(truth, answers, out=None):
    t = Truth(truth); by = {c["case"]: c for c in t.cases}; A = read(answers, sorted(by)); rows, groups, restart = [], [], []
    for n, c in by.items():
        k = (c["run"], c["step"]); others = [(d["run"], d["step"]) for d in t.cases if d["run"] == c["run"] and d["step"] != c["step"]]; a = A.get(n, {"texts": [], "words": [], "restart": {"claimed": False, "confidence": 0.}}); best = {}
        for x in a.get("texts", []):
            if x.get("library") is not None: r, kind, cmd, what, _ = t.lib[x["library"]]; q = (r, tuple(sorted(files_of(cmd, what))) or clean(what))
            else: w = clean(x["path"]); q = (x.get("repository"), tuple(sorted({w.rstrip("/")} if w.startswith("/") else files_of("shell", w))) or w)
            if q not in best or x["confidence"] > best[q]["confidence"]: best[q] = x                      # the same file or command counts once per case, with its highest confidence
        for x in best.values():
            v, lines = t.judge(x, k); ch_ = [t.judge(x, o) for o in others]; ch = [y[0] for y in ch_]; rows.append(dict(case=n, run=c["run"], analyst=c["analyst"], distance=c["distance"], text=x.get("library") if x.get("library") is not None else clean(x.get("path")), confidence=x["confidence"], verdict=v, lines=bool(lines), chance_right=ch.count("R") / len(ch), chance_partly=ch.count("P") / len(ch), chance_right_with_the_same_lines=sum(y[0] == "R" and y[1] for y in ch_) / len(ch)))
        for g in a.get("words", []):
            ok, sg = t.words(g, k); ch = [t.words(g, o)[0] for o in others]; say = {"up": 1, "down": -1}.get(g.get("sign")); groups.append(dict(case=n, run=c["run"], analyst=c["analyst"], tokens=len(g["tokens"]), confidence=g["confidence"], right=bool(ok), sign_said=say, sign_right=None if say is None else bool(ok and sg == say), chance_right=float(np.mean(ch))))
        restart.append(dict(case=n, claimed=bool(a["restart"]["claimed"]), confidence=a["restart"]["confidence"]))
    sure = [r for r in rows if r["confidence"] >= .8]; share = lambda x, f: round(sum(f(r) for r in x) / len(x), 4) if x else None; signs = [g for g in groups if g["sign_right"] is not None]; hit = {r["case"] for r in sure if r["verdict"] == "R"}
    res = dict(named=len(rows), named_sure=len(sure), sure_right=share(sure, lambda r: r["verdict"] == "R"), sure_partly=share(sure, lambda r: r["verdict"] == "P"), sure_wrong=share(sure, lambda r: r["verdict"] == "W"), sure_right_with_the_same_lines=share(sure, lambda r: r["verdict"] == "R" and r["lines"]), sure_right_by_chance=share(sure, lambda r: r["chance_right"]), sure_right_with_the_same_lines_by_chance=share(sure, lambda r: r["chance_right_with_the_same_lines"]),
               steps_with_a_right_sure_text=len(hit), steps_with_a_sure_text=len({r["case"] for r in sure}), signs=len(signs), signs_right=share(signs, lambda g: g["sign_right"]), signs_right_run_1=share([g for g in signs if g["run"] == 1], lambda g: g["sign_right"]), signs_right_among_right_groups=share([g for g in signs if g["right"]], lambda g: g["sign_right"]),
               groups=len(groups), groups_right=share(groups, lambda g: g["right"]), groups_right_by_chance=share(groups, lambda g: g["chance_right"]), false_restarts=sum(r["claimed"] for r in restart),
               confidence_texts=brier([r["confidence"] for r in rows], [r["verdict"] == "R" for r in rows]), confidence_groups=brier([g["confidence"] for g in groups], [g["right"] for g in groups]), confidence_restart=brier([r["confidence"] for r in restart], [0] * len(restart)))
    a = bool(sure) and res["sure_right"] >= .75 and res["sure_right_by_chance"] <= .10; b = len(hit) >= 8; c = bool(signs) and res["signs_right"] >= .85; d = res["false_restarts"] <= 1
    res["criteria"] = dict(a=a, b=b, c=c, d=d, verdict="works" if a and b and c and d else "sometimes, and then rightly" if a and c and d else "does not work"); res["by_part"] = {f"{w} {v}": dict(sure=len(x), right=share(x, lambda r: r["verdict"] == "R"), chance=share(x, lambda r: r["chance_right"])) for w, vs in (("run", (1, 2)), ("analyst", ("A", "B"))) for v in vs if (x := [r for r in sure if r[w] == v]) or True}
    res["by_distance"] = {f"{lo}-{hi} steps before the checkpoint": dict(sure=len(x), right=share(x, lambda r: r["verdict"] == "R"), chance=share(x, lambda r: r["chance_right"]), steps_with_a_right_sure_text=len({r["case"] for r in x if r["verdict"] == "R"})) for lo, hi in ((0, 0), (1, 2), (3, 5), (6, 9)) if (x := [r for r in sure if lo <= r["distance"] <= hi]) or True}
    print(json.dumps(res, indent=1)); [print(r) for r in rows]; [print(g) for g in groups]
    if out: json.dump(dict(result=res, texts=rows, words=groups, restart=restart), open(out, "w"), indent=1)
    return res
if __name__ == "__main__":
    if sys.argv[1] == "check": print("format fine:", sorted(read(sys.argv[2], [f"case_{i:02d}" for i in range(1, 17)])))
    else: main(*sys.argv[1:4])

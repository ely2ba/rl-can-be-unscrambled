"""Exact revisions of all repositories, and where the output matrices lie in their files (file, first byte, number form, shape).

python places.py [name ...]        writes  WORK/finished/work/places.json"""

from library import *
from models import *

O = W + "places.json"
J = json.load(open(O)) if os.path.exists(O) else {"rev": {}, "head": {}}


def rev(repo, v):
    k = repo + "@" + v
    if k not in J["rev"]:
        r = repo.replace("datasets/", "", 1)
        u = f"{HF}api/{'datasets' if repo.startswith('datasets/') else 'models'}/{r}" + (
            "" if v == "main" else "/revision/" + urllib.parse.quote(v, safe="")
        )
        x = js(u)
        J["rev"][k] = dict(sha=x.get("sha"), modified=x.get("lastModified"))
        time.sleep(0.4)
    return J["rev"][k]["sha"]


def head_(repo, sha):
    k = repo + "@" + sha
    if k not in J["head"]:
        wm = wmap(repo, sha)
        n = next(x for x in ("lm_head.weight", "output.weight") if x in wm)
        J["head"][k] = where(repo, n, sha, wm)
        J["head"][k]["input_table"] = next((x for x in NAMES if x in wm), None)
        time.sleep(0.3)
    return J["head"][k]


if __name__ == "__main__":
    only = sys.argv[1:] or list(M)
    for m in only:
        f, fv, s, sv, *_ = M[m]
        D = M[m][7]
        try:
            head_(f, rev(f, fv))
            head_(s, rev(s, sv))
            [rev(d, v) for d, v, _ in D]
        except Exception as e:
            print(m, repr(e)[:160], flush=True)
        json.dump(J, open(O, "w"), indent=1)
    print(len(J["rev"]), "revisions", len(J["head"]), "matrices")

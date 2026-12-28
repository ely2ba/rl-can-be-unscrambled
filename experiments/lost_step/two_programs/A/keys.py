"""One key per file or command, so that parts and versions of one file count as one name."""
import re, os.path
from common import *
def file_of(cmd):
    """the one file or folder a shell command prints, or None"""
    p = [x.rstrip("/.,:") for x in re.findall(r"/testbed/[^\s|;<>'\"&)(]+", cmd)]; p = list(dict.fromkeys(p))
    if len(p) == 1: return p[0]
    if not p:
        m = re.search(r"cd /testbed(?:/)? *&& *(?:cat|head|tail|sed|nl|less|more)\b(.*)", cmd)
        if m:
            q = [x for x in re.split(r"[\s|;<>'\"&)(]+", m[1]) if ("/" in x or re.search(r"\.\w{1,5}$", x)) and not x.startswith("-")]; q = list(dict.fromkeys(q))
            if len(q) == 1: return "/testbed/" + q[0].lstrip("./")
    return None
def make_keys(lib):
    where = {}
    for i, (call, what, rng) in enumerate(lib.texts):
        r = int(lib.repository[i])
        if r >= 0 and call != "shell": where.setdefault(what.rstrip("/"), set()).add(r)
    keys = []; one = {k: next(iter(v)) for k, v in where.items() if len(v) == 1}
    for i, (call, what, rng) in enumerate(lib.texts):
        r = int(lib.repository[i]); kind = lib.kinds[lib.kind[i]]
        if call != "shell": p = what.rstrip("/") or what
        else: p = file_of(what) if kind == "file" else None
        if p: keys.append((one.get(p, r) if r < 0 else r, "path", p))
        else: keys.append((r, "cmd", re.sub(r"\s+", " ", what).strip()))
    names = {k: j for j, k in enumerate(dict.fromkeys(keys))}; return np.array([names[k] for k in keys]), list(names)
MADE = re.compile(r"/testbed/(?:[\w.-]*(?:reproduce|repro|test_fix|test_issue|edge_case|debug|verify|comprehensive|final|simple|check|demo|example_|test_)[\w.-]*\.(?:py|txt|html|cfg|ini|json|sh|yaml|md))$")

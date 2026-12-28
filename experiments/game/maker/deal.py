"""Deals the blind game out. Runs after `falsify.py practice` and `falsify.py exam <base>`; the key is read only to find each case's receipt and to swap weights inside a family; nothing of it is printed.
    python deal.py folders <base>                 plan43/north, east (everything), south (receipt), west (log only), and <base>/wrong (weights of another piece of the same family, for the players' frozen programs)
    python deal.py read <folder with cases> [workers]     runs the reading tools on every case that has weights/ or receipt.npz and no reading yet, a few at a time
    python deal.py east                                   gives east its own copy of every reading made at north
    python deal.py sums <out.json>                        checksum of every file the players were given; the same again after the play shows whether anybody wrote into them
Weights and shared arrays are hard links, so nothing is stored twice; readings are copies."""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; PLAY = Path(os.environ.get("PLAY", HERE.parent / "plan43")); PY = HERE.parent / "gvenv/bin/python"
GROUP = {"a": "adapters", "b": "adapters", "c": "full", "d": "full", "e": "twins", "f": "fourth"}; STAMP = (1798113600, 1798113600); HAS = {"north": "weights", "east": "weights", "south": "receipt", "west": "texts"}
TOOLS = {"adapters": ("reading.py", "read_case.py", "read_receipt.py", "TOOLS.md"), "full": ("read_case.py", "read_receipt.py", "TOOLS.md"),
         "twins": ("read_case.py", "read_receipt.py", "show_text.py", "TOOLS.md"), "fourth": ("read_case.py", "read_receipt.py", "TOOLS.md")}


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True); os.link(src, dst)


def tree(src, dst):
    for f in sorted(src.rglob("*")):
        if f.is_file(): link(f, dst / f.relative_to(src))


def one(case, kind, new, receipt, weights=None):
    for name in ("log.npz", "rule.json", "family.txt", "truth.json"):
        if (case / name).exists(): link(case / name, new / name)
    if kind == "weights": tree((weights or case) / "weights", new / "weights")
    if kind == "receipt" and receipt.exists(): link(receipt, new / "receipt.npz")


def receipt_of(source, family):
    return HERE / "honest" / f"receipts_{GROUP[family]}" / ("practice" if "practice" in Path(source).parts else family) / Path(source).name / "receipt.npz"


def folders(base):
    key = json.loads((base / "sealed/key.json").read_text()); by = {}
    for code, k in key.items(): by.setdefault(k["family"], []).append(code)
    exam = json.loads((HERE / "exam.json").read_text()); assert not PLAY.exists() and not (base / "wrong").exists()
    for who, kind in HAS.items():
        for code, k in key.items(): one(base / "cases" / code, kind, PLAY / who / "cases" / code, receipt_of(k["source"], k["family"]))
        for family, names in exam["practice"].items():
            for i, f in enumerate(names, 1): one(HERE / "practice" / family / f"p{i}", kind, PLAY / who / "practice" / family / f"p{i}", receipt_of(f, family))
        for page in ("PLAYER.md", "FORMAT.md"): shutil.copy(HERE / page, PLAY / who / page)
        if kind in ("weights", "receipt"):
            for g, names in TOOLS.items():
                for n in names:
                    if (HERE / "tools" / g / n).exists() and not (kind == "receipt" and g == "fourth"): (PLAY / who / "tools" / g).mkdir(parents=True, exist_ok=True); shutil.copy(HERE / "tools" / g / n, PLAY / who / "tools" / g / n)
            tree(HERE / "shared", PLAY / who / "shared")
        tree(HERE / "tok", PLAY / who / "tok")
    for code, k in key.items():
        mates = sorted(by[k["family"]]); one(base / "cases" / code, "weights", base / "wrong" / code, None, base / "cases" / mates[(mates.index(code) + 1) % len(mates)])
    for p in sorted(PLAY.rglob("*"), reverse=True): os.utime(p, STAMP)
    print({who: len(list((PLAY / who / "cases").iterdir())) for who in HAS}, "receipts", len(list((PLAY / "south/cases").glob("*/receipt.npz"))))


def read(root, workers):
    todo = [d for d in sorted(p.parent for p in root.rglob("log.npz")) if not (d / "reading.npz").exists() and ((d / "weights").exists() or (d / "receipt.npz").exists())]; running, logs = [], HERE / "play_logs"; logs.mkdir(exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"); free = lambda: int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemAvailable"))) // 1024; print(len(todo), "to read", flush=True)
    tools = root if (root / "tools").exists() else HERE
    while todo or running:
        for r in running[:]:
            if r[0].poll() is not None:
                running.remove(r); made = r[1] / "reading_receipt.npz"
                if made.exists(): made.rename(r[1] / "reading.npz")
                print(time.strftime("%H:%M:%S"), r[1].relative_to(root), "ok" if (r[1] / "reading.npz").exists() else f"FAILED ({r[0].returncode})", f"{time.time() - r[2]:.0f} s", flush=True)
        if todo and len(running) < workers and free() > 3500:
            d = todo.pop(0); g = GROUP[(d / "family.txt").read_text().strip()]; tool = tools / "tools" / g / ("read_receipt.py" if (d / "receipt.npz").exists() else "read_case.py")
            running.append((subprocess.Popen(["nice", "-n", "4", str(PY), "-B", str(tool), str(d)] + ([str(d / "receipt.npz")] if (d / "receipt.npz").exists() else []),
                            stdout=open(logs / f"{root.name}_{d.parent.name}_{d.name}.log", "w"), stderr=subprocess.STDOUT, env=env, cwd=tool.parent), d, time.time()))
        time.sleep(2)


def east():
    n = 0
    for f in sorted((PLAY / "north").glob("*/**/reading.npz")):
        if "work" not in f.parts: g = PLAY / "east" / f.relative_to(PLAY / "north"); shutil.copy(f, g); os.utime(g, STAMP); os.utime(f, STAMP); n += 1
    print(n, "readings copied")


def sums(out):
    given = [f for who in HAS for part in ("cases", "practice", "tools", "shared", "tok") for f in sorted((PLAY / who / part).rglob("*")) if f.is_file() and "__pycache__" not in f.parts]; seen, o = {}, {}
    for f in given:
        i = f.stat().st_ino
        if i not in seen: seen[i] = hashlib.sha256(f.read_bytes()).hexdigest()
        o[str(f.relative_to(PLAY))] = seen[i]
    Path(out).write_text(json.dumps(o, indent=0, sort_keys=True)); print(len(o), "files,", len(seen), "different on disk; checksum of the list", hashlib.sha256(Path(out).read_bytes()).hexdigest())


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "folders": folders(Path(sys.argv[2]).resolve())
    elif what == "read": read(Path(sys.argv[2]).resolve(), int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    elif what == "east": east()
    elif what == "sums": sums(sys.argv[2])

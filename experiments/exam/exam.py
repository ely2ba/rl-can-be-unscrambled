"""The exam from the download to the verdict. Started by exam.sh, which first checks the seal. Every part is a program of its own, so that its memory is given back; a part whose result is there is not run again.
If the log of the exam run cannot be had, lacks a field or is too poor, the substitute takes its place: decided before any reward has been compared with a weight. Afterwards there is no way back.
The tests run in two lanes side by side if 5 GB of memory are free, else one after the other; that changes no number."""
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from runs import RUNS, WORK

HERE, TRIES = Path(__file__).resolve().parent, 3
LOG, lock, alone = Path(WORK) / "exam.log", threading.Lock(), []


def tell(line, lane=""):
    """to exam.log and to the screen, if that is still there"""
    with lock, open(LOG, "a") as log:
        log.write(lane + line)
        try:
            print(lane + line, end="", flush=True)
        except OSError:
            pass


def run(*args, lane=""):
    """one program; its output goes to the screen and to exam.log. -> exit code"""
    tell(f"== {' '.join(args)} {time.strftime('%d %b %H:%M:%S', time.gmtime())} UTC\n", lane)
    p = subprocess.Popen([sys.executable, "-B", str(HERE / args[0]), *args[1:]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=HERE, env={**os.environ, "EXAM_WORK": WORK}, pass_fds=[x.fileno() for x in alone])
    for x in p.stdout:
        tell(x, lane)
    return p.wait()


def prepare(name):
    """fetch and check. -> can the tests be run on it? The programs answer 3: this run cannot be used; 75: network or disk; anything else but 0: broke off"""
    known = Path(WORK) / name / "check.json"
    if known.exists():
        return json.loads(known.read_text())["enough"]
    for program in ("get.py", "check.py"):
        for turn in range(TRIES):
            code = run(program, name)
            if code in (0, 3):
                break
            time.sleep(60)
        if code == 75:
            raise SystemExit("the network failed or the disk is full; start the same command again")
        if code:
            return False
    return True


def lane(name, results, parts, mark):
    for file, args in parts:
        for turn in range(TRIES):
            if (results / file).exists() or run(args[0], name, *args[1:], lane=mark) == 0:
                break
        else:
            tell(f"{args[0]} broke off {TRIES} times; its test ends as CANNOT TELL and the verdict says so\n", mark)


def main():
    Path(WORK).mkdir(parents=True, exist_ok=True)
    alone.append(open(Path(WORK) / "lock", "w"))                           # held by this program and by those that it starts: two exams at a time would spoil each other's files
    try:
        fcntl.flock(alone[0], fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"the exam is running already, or a program of an earlier start still is; see {LOG}")
    choice = Path(WORK) / "which.txt"
    if not choice.exists():
        name = "exam" if prepare("exam") else "substitute" if prepare("substitute") else None
        if name is None:
            raise SystemExit("neither the exam run nor the substitute can be used: every test ends as CANNOT TELL")
        choice.write_text(name)
    name = choice.read_text()
    results = Path(WORK) / name / "results"
    one = [("single.json", ("single.py",)), ("audit_label.json", ("audit.py", "label")), ("audit_problem.json", ("audit.py", "problem")), ("trained.json", ("trained.py",))]
    two = [("twologs_C.json", ("twologs.py", "C")), ("twologs_T.json", ("twologs.py", "T"))]
    free = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6
    if free > 5:
        lanes = [threading.Thread(target=lane, args=(name, results, parts, mark)) for parts, mark in ((one, "1| "), (two, "2| "))]
        for x in lanes:
            x.start()
        for x in lanes:
            x.join()
    else:
        lane(name, results, one + two, "")
    c = json.loads((Path(WORK) / name / "check.json").read_text())
    tell("\nRUN: " + RUNS[name]["name"] + ("" if name == "exam" else "   (THE SUBSTITUTE)") + "\n")
    tell("FALLBACKS USED: " + json.loads((Path(WORK) / name / "facts.json").read_text())["fallbacks"] + "\n")
    tell("The log " + ("DIFFERS FROM ITS CARD in: " + ", ".join(c["differs"]) if c["differs"] else "agrees with its card where the two can be compared") + "\n")
    run("verdict.py", name)


if __name__ == "__main__":
    main()

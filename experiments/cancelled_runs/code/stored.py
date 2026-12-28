"""the seal between reading and scores: every output of the reading must stand in stored.sha256 and be unchanged before a score of v4 or v5 is opened"""
import hashlib
H = "/tmp/claude-0/s/625040582971/scratchpad/plan87/weights/"


def check():
    sums = [x.split() for x in open(H + "stored.sha256") if len(x.split()) == 2 and len(x.split()[0]) == 64]; names = {n for _, n in sums}
    assert {"out/reading.json", "out/reading.npz", "out/search_v4.npz", "out/search_v5.npz", "out/search_both.npz", "out/early.json"} <= names, "store the reading first"
    for h, n in sums: assert hashlib.sha256(open(H + n, "rb").read()).hexdigest() == h, n + " was changed"

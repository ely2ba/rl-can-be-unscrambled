"""A world = rewards + changes of the adapter.

'real' is the public run; its rewards can be opened only after method.sha256 exists. 'toy...' are made-up rewards laid into made-up
changes (toy.py, not here), with the real texts of the first 100 steps."""

import sys
from engine import *
import rules as RU


class World:
    def __init__(s, name):
        s.name = name
        s.real = name == "real"
        s.A = answers()
        s.cut = s.A["cut"]
        s.n = s.A["n"]
        s.folder = DL if s.real else HOME + f"toy/{name}/"
        s.out = OUT + name + "/"
        os.makedirs(s.out, exist_ok=True)
        s.steps = STEPS if s.real else 100
        s.use = [tuple(u) for u in json.load(open(TMP + "layers.json"))] if s.real else [(40, 0), (40, 1)]
        s.single = [(a, a + 50) for a in range(0, s.steps, 50)]
        s.pairs = s.single + [(0, s.steps)]
        s.M = len(s.single)  # last pair: first and last save only
        if s.real:
            assert os.path.exists(HOME + "method.sha256"), "the method isn't fixed yet: the marks stay closed"
        s.marks = np.load(HOME + "sealed/marks.npy") if s.real else np.load(s.folder + "marks.npy")

    def change(s, a, b, white):
        return change(a, b, s.use, s.folder, white)

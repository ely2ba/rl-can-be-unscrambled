"""The same reading from a receipt instead of the weights: 1,024 bytes for every step.
    python read_receipt.py <case folder with log.npz and rule.json> <receipt.npz> [--set answers.npy] [--shared folder] [--out
    file]        writes <case folder>/reading_receipt.npz (same fields as reading.npz)
The receipt holds, for every step, the SIGNS of 8,192 numbers: the change of the output half of one late matrix (output of the
attention in the last layer), times the input half before the step, times one input direction that was fixed beforehand on other
training.
Both updates of a step are mixed in it and can't be told apart. Nothing is learned here from the log but the scale: the direction
was fixed before."""

import argparse, time
import numpy as np
from read_case import ANGLE, C1, C2, OUT, V1, V2, Reading, Shared, finish


def shares(ratio):
    """how strongly the first and the second gradient show in the sum of both updates, if the second is `ratio` times as large"""
    t = ratio * np.tan(ANGLE)
    move = 1 + (C1 + C2 * t) / np.sqrt(V1 + V2 * t**2)
    return (move * np.cos(ANGLE)).mean() * 2, (move * np.sin(ANGLE)).mean() * 2 / ratio


class Receipt(Reading):
    MISS = dict(
        pay=(2.3, 0.143), thinking=(2.2, 0.151), rest=(1.8, 2.36), undrawn=(2.7, 0.0)
    )  # measured beforehand on receipts of training that is in no case

    def __init__(self, case, receipt, shared=None, say=lambda *x: None):
        t0 = time.time()
        self.prepare(case)
        sh = Shared(shared)
        F = self.texts(sh)
        say("pushes foretold from the texts, %.0f s" % (time.time() - t0))
        bits = np.load(receipt)["signs"]
        self.K, self.b = self.G, []
        for r, i in enumerate(self.of):
            if r >= len(bits):
                self.drop(r, say)
                self.b.append(None)
                continue
            self.b.append(
                [
                    sh.times(F[:, i].reshape(-1, OUT), np.unpackbits(bits[r])[:, None].astype(np.float32) * 2 - 1)
                    .astype(float)
                    .reshape(2, len(i))
                ]
            )
        self.odd = np.full(self.steps, np.nan)
        self.scale()

    def amounts(self, r):
        i = self.of[r]
        s = [self.size(r, j) for j in (0, 1)]
        a, b = shares(s[1] / s[0])
        return [np.where(self.log["draws"][i] == 0, a + b, a * self.draws[0][i] + b * self.draws[1][i]) / s[0]]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("receipt")
    p.add_argument("--set")
    p.add_argument("--shared")
    p.add_argument("--out")
    a = p.parse_args()
    t0 = time.time()
    say = lambda *x: print(*x, flush=True)
    finish(Receipt(a.case, a.receipt, a.shared, say), a, "reading_receipt.npz", t0, say)

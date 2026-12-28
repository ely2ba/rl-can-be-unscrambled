"""AFTERWARDS. Are the false alarms of the main run one family? Counts in the log of Tests-32B, second run, no weights: how many responses hold the line <file path="conftest.py"> (a file that switches the tests off), in every fifty steps,
and which of the accused true logs X belong to words that stand in this line. Together = correlation, over all responses from step 151 on, between holding the word and holding the line.
    python family.py <folder with the log tables of fetch.py> <results of the main number: tests32_C.npz> <tokenizer.json of the model>"""
import sys

import numpy as np
from tokenizers import Tokenizer

LINE, FROM = '<file path="conftest.py">', 151


def main(log, result, tokenizer):
    read, d = Tokenizer.from_file(tokenizer), np.load(result)
    accused = [int(w) for w in d["words"][d["X"] > 3]]
    inside, holds, line, step = set(read.encode(LINE, add_special_tokens=False).ids), [], [], []
    for k in range(1, 391):
        t = np.load(f"{log}/step_{k - 1:03d}.npz", allow_pickle=False)     # the files count from 0
        for x in np.split(t["tok"], np.cumsum(t["n"])[:-1]):
            line.append(LINE in read.decode(x.tolist()))
            holds.append(np.isin(accused, x))
            step.append(k)
    line, holds, step = np.array(line, float), np.array(holds, float), np.array(step)
    print("responses", len(line), "with the line", int(line.sum()), "| from step", FROM, "on:", int((step >= FROM).sum()), "with the line %.0f %%" % (100 * line[step >= FROM].mean()))
    for a in range(1, 391, 50):
        s = (step >= a) & (step < a + 50)
        print("  steps %3d to %3d: %.0f %% of %d" % (a, min(a + 49, 390), 100 * line[s].mean(), s.sum()))
    late = step >= FROM
    r = [np.corrcoef(h, line[late])[0, 1] for h in holds[late].T]
    for w, c, z in sorted(zip(accused, r, d["X"][d["X"] > 3]), key=lambda x: -x[1]):
        print("  %-14r answer %.1f standard errors | together with the line %.2f | piece of the line: %s" % (read.decode([w]), z, c, w in inside))
    print("accused", len(accused), "| pieces of the line", sum(w in inside for w in accused), "| together with the line above .5:", sum(c > .5 for c in r))


if __name__ == "__main__":
    main(*sys.argv[1:])

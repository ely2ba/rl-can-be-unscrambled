"""Three planned looks at the main run with one loading of its log (it takes minutes): 7d without the course over time, 7b the paper's layers 48 to 57 instead of the last ten, and AFTERWARDS the size of the signal (why.py).
The sealed functions do the work; this file only calls them one after the other.
    python several.py <folder for the results>"""
import sys
from pathlib import Path

import twologs_late
from twologs_late import DATA, pick, test
import numpy as np
import why

if __name__ == "__main__":
    folder = Path(sys.argv[1])
    run = pick("tests32")
    run.once = False                                                       # the lists v are needed again
    why.pick = lambda name: run
    why.main(folder, ["tests32"])
    test(run, "T", folder / "tests32_T")
    run.weights(np.load(DATA / "B_390.npy"), None, "48 to 57")
    test(run, "C", folder / "tests32_48_C")

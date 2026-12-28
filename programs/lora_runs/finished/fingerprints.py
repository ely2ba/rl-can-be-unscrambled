"""One fingerprint of eight bytes for each row of the input embedding of every start and finished model. Where start and end differ, the
training moved the row: its token stood in a trained text. So the choice of texts can be checked without the makers.

    python fingerprints.py [name ...]        two times the size of an input embedding per model, 0.8 to 3 GB of traffic

writes  WORK/finished/work/h/<name>.npz"""

from library import *
from models import FP, M

SAMPLE = ("amqa", "lego_ds", "lego_op", "rst10", "skill", "tir")  # for these only every eighth block of 512 rows was read

if __name__ == "__main__":
    for key in sys.argv[1:] or M:
        final, final_revision, start, start_revision = M[key][:4]
        a, b, form = FP[key]
        if key in SAMPLE:
            some_prints(start, a, start_revision)
            some_prints(final, b, final_revision)
        else:
            forms = sorted({f for x, _, f in FP.values() if x == a})  # some final models are published in another number form
            prints(start, a, start_revision, forms)
            prints(final, b, final_revision, [form])

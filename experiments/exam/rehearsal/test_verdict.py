"""verdict.py against rules.md, sentence by sentence, with made-up results on both sides of every limit.
    python rehearsal/test_verdict.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from base import wilson
import verdict as V

P, F, O, count = "passed", "failed", "cannot tell", 0


def same(got, want, what):
    global count
    count += 1
    assert got[0].split(":")[0] == want, (what, got, want)


# (a)
single = lambda low, share, high, foreign, pairs=3000, questions=300: dict(whole=dict(low=low, share=share, high=high, pairs=pairs, questions=questions), foreign=foreign)
for x, want in ((single(.55, .60, .65, .55), P), (single(.549, .60, .65, .50), O), (single(.60, .62, .64, .58), O), (single(.50, .52, .549, .50), F), (single(.50, .52, .551, .50), O), (single(.9, .95, 1., .5, pairs=2999), O),
                (single(.9, .95, 1., .5, questions=299), O), (single(.40, .45, .54, .5, pairs=2999), O), (single(.60, .70, .80, None), P)):
    same(V.a(x), want, x)


# (c)
def two(found, promised, x, h, n=3500, half=150, quarter=80, course=None):
    f = {k: dict(found=a, of=200, promised=promised) for k, a in (("1.0", found), ("0.5", half), ("0.25", quarter))}
    t = {k: dict(accused=a, of=n, share=a / n, interval=wilson(a, n)) for k, a in (("X", x), ("H", h))}
    return dict(false=f, true=t, course=course, explained=.05, stands_out=50.)


for x, want in ((two(160, .9, 35, 0), P), (two(159, .8, 35, 0), F), (two(159, .79, 35, 0), O), (two(200, .9, 36, 0), O), (two(200, .9, 60, 0), F), (two(159, .79, 60, 0), F), (two(10, .1, 0, 0), O), (two(200, .9, 0, 200), P)):
    same(V.c(x), want, x)
assert "WARNING" in V.c(two(200, .9, 0, 106))[1] and "WARNING" not in V.c(two(200, .9, 0, 105))[1]


# (d), (e), correction 2
def audit(f, p, whole=1., half=1., half_p=1., low=0.):
    """f, p: alarms of the real groups with and without the correction at the three sizes; the lower end of the interval lies .02 below, but `low` lower for the first"""
    side = lambda a, h: {k: dict(real=dict(alarms=v, interval=[v - .02 - (low if i == 0 else 0), v + .02], found={"1.0": whole, "0.5": h, "0.25": 0.}), random=dict(alarms=.01)) for i, (k, v) in enumerate(zip(V.SIZES, a))}
    return dict(F=side(f, half), P=side(p, half_p))


quiet, loud, between = (.01, .05, .03), (.01, .02, .071), (.01, .02, .06)
for x, d, e, second in ((audit(quiet, loud), P, P, "confirmed"), (audit(quiet, quiet), P, P, "not tested"), (audit(loud, loud), F, P, "refuted"), (audit(loud, (.01, .02, .5)), F, P, O), (audit(between, loud), O, P, O),
                        (audit(quiet, between), P, P, O), (audit(quiet, loud, whole=.49, half=.1, half_p=.1), O, O, "confirmed"), (audit(quiet, loud, whole=.5, half=.1, half_p=.1), P, O, "confirmed"),
                        (audit(quiet, loud, whole=.8, half=.79), P, F, "refuted"), (audit(quiet, loud, whole=.8, half=.8), P, P, "confirmed"), (audit(quiet, loud, half=.79, half_p=.98), P, F, "confirmed")):
    same(V.d(x), d, x), same(V.e(x), e, x), same(V.second_correction(x), second, x)
for f in (V.d, V.e, V.second_correction):
    same(f(dict(blind="nothing was read")), O, "blind")

# correction 1: t with, u without the course
for t, u, want in ((two(190, .9, 35, 105), two(180, .9, 71, 0), "confirmed"), (two(190, .9, 35, 105), two(180, .9, 18, 71), "confirmed"), (two(190, .9, 35, 0), two(180, .9, 17, 71), "refuted"),
                   (two(190, .9, 35, 0), two(180, .9, 70, 70), "not tested"), (two(190, .9, 36, 0), two(180, .9, 71, 0), O),
                   (two(190, .9, 35, 106), two(180, .9, 71, 0), O), (two(190, .9, 71, 0), two(180, .9, 200, 0), "refuted"), (two(190, .9, 20, 0), two(180, .9, 2, 0), "refuted"), (two(169, .9, 0, 0), two(200, .9, 71, 0), "refuted"),
                   (two(170, .9, 0, 0), two(200, .9, 71, 0), "confirmed")):
    same(V.first_correction(t, u), want, (t["true"], u["true"]))
fell = [1.] * 28 + [.9] + [.3] * 14                                        # 43 pieces of ten steps: the rate falls after step 280, the piece 281 to 290 is left out
assert "before: 0.30 (the true rate: .25; agrees)" in V.first_correction(two(190, .9, 0, 0, course=fell), two(190, .9, 0, 0), 280)[1]
assert "does not agree" in V.first_correction(two(190, .9, 0, 0, course=[1.] * 43), two(190, .9, 0, 0), 280)[1]

# do log and weights fit?
weak = lambda z: dict(two(5, .1, 0, 0), stands_out=z)
for s, t, want in ((single(.48, .5, .52, .5), weak(4.9), "log and weights do not fit"), (single(.48, .5, .52, .5), weak(5.), "they fit"), (single(.6, .7, .8, .5), weak(1.), "they fit")):
    same(V.fits(s, t), want, want)
print("all", count, "made-up results are judged as the rules say")

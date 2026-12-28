"""Theory only, no data: share of a row's way that lies before the checkpoint, if Adam's counter runs on, and if it begins again at 1 behind the checkpoint of step 50 (moments kept). Which n would a clock without the restart read?"""
import numpy as np
def way(g, n, count=200, after=40, restart=None):
    m = v = a = e = 0.
    for j in range(n + after):
        m = .9 * m + (.1 * g if j == 0 else 0); v = .999 * v + (.001 * g * g if j == 0 else 0); t = count - n + 1 + j if j < n or restart is None else j - n + restart
        d = m / (1 - .9 ** t) / (np.sqrt(v / (1 - .999 ** t)) + 1); a, e = (a + d, e) if j < n else (a, e + d)
    return a, a + e
ns = range(1, 45); run_on = np.array([np.mean([way(g, n)[0] / way(g, n)[1] for g in (1., 30.)]) for n in ns])
print("gradient (epsilons) | way in all (learning rates) | n true -> n that a clock without restart reads")
for g in (.03, .1, .3, 1, 3, 10, 30, 100, 1000):
    print(f"{g:6} | {way(g, 4)[1]:5.2f} running on, {way(g, 4, restart=1)[1]:5.2f} restart |", " ".join(f"{n}->{1 + int(np.abs(run_on - way(g, n, restart=1)[0] / way(g, n, restart=1)[1]).argmin())}" for n in range(1, 9)))

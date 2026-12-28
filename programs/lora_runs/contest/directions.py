"""Once for every run, before main1.py: the direction of every change of the weights and the main axis of the read rows.

    python directions.py [run ...]        without names all 13 runs; half an hour, 1.7 GB of memory

C: for every change a matched filter with the logged reward; N: products of the changes' columns; G: how much of every combination of
columns lies along the responses' vectors (no reward in N and G). Prints how far the reward's direction agrees with the main axes.

reads   WORK/logs/contest/, WORK/contest/out/E_CV_all.npz        writes  WORK/contest/out/dirs_<run>.npz"""

from core import *

W = filt()
for run in sys.argv[1:] or N13:
    t = time.time()
    R = Run(run)
    V = through(R.V, W)
    ch = Changes(run, W, R.T)
    C = directions(ch, V, R.adv)
    G = []
    for n in range(len(ch.w)):
        i = ch.span[n]
        H = (V[i[0] : i[-1] + 1] @ ch.Y[n]) * ch.k(n)[:, None]
        G.append((H.T @ H).double())
    G = sum(g / g.diagonal().sum() for g in G)
    G = G / G.diagonal().mean()
    c = sum(x / x.norm() for x in C)
    c = c / c.norm()
    axes = {name: torch.linalg.eigh(m)[1] for name, m in (("changes", ch.N), ("rows", G))}
    near = {name: [round(float(abs(q[:, -j] @ c)), 2) for j in (1, 2, 3)] for name, q in axes.items()}
    print(run, len(C), "changes; cosine of the reward's direction with their main axes", near, round(time.time() - t), "s", flush=True)
    np.savez(ME + f"out/dirs_{run}.npz", C=torch.stack(C).numpy(), N=ch.N.numpy(), G=G.numpy(), w=np.array(ch.w))

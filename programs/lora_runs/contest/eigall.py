"""The eigenvectors of the mean of both halves.        writes  WORK/contest/out/E_CV_all.npz"""

from base import *

C = (np.load(ME + "out/CV_a.npy") + np.load(ME + "out/CV_b.npy")) / 2
lam, U = torch.linalg.eigh(torch.from_numpy(C))
np.savez(ME + "out/E_CV_all.npz", lam=lam.flip(0).numpy(), U=U.flip(1).numpy().astype(np.float32))
print(lam.flip(0)[:5], (lam > 1 / 5120).sum())

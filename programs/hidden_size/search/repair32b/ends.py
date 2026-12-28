"""The whole change from the start model to the last checkpoint, for the rows that the corrected reader uses. A module."""

from core import *

_z = np.load(H + "dsize.npz")
_sc = _z["sc"]
_pos = np.full(len(_sc), -1)
_pos[_z["keep"]] = np.arange(len(_z["keep"]))
_D8 = np.load(H + "d8.npy", mmap_mode="r")


def full(i):
    j = _pos[i]
    assert (j >= 0).all()
    k = np.asarray(_D8[j]).astype(np.float32)
    return np.sign(k) * (k / 127) ** 2 * _sc[i][:, None]

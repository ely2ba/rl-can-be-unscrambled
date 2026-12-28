"""Do the small files hold what they promise, and does the trainer survive every mistake?"""
import os

import numpy as np
import pytest

import logcheck as lc
from logcheck.rows import as_numpy, to_bf16
from made_up import UPDATES, train
from test_read import moves


class FakeTensor:
    """Has the methods of a torch tensor on a graphics card that logcheck uses, and nothing else"""

    def __init__(self, data):
        self.data, self.shape = data, data.shape

    def __len__(self):
        return len(self.data)

    def __getitem__(self, rows):
        return FakeTensor(self.data[rows])

    detach = float = cpu = lambda self: self

    def numpy(self):
        return self.data


def test_a_changed_text_no_longer_fits_its_hash():
    digest, salt = lc.commit([1, 2, 3], [4, 5])
    assert lc.belongs([1, 2, 3], np.array([4, 5]), salt, digest)
    assert not lc.belongs([1, 2, 3], [4, 6], salt, digest)
    assert not lc.belongs([1, 2], [3, 4, 5], salt, digest)            # the border counts, too
    assert not lc.belongs([1, 2, 3], [4, 5], "00" * 16, digest)
    assert lc.commit([1, 2, 3], [4, 5])[0] != digest                  # a new salt every time
    assert lc.belongs("Hello", "world", *reversed(lc.commit("Hello", "world")))


def test_one_file_per_checkpoint_is_enough_for_the_reading(tmp_path):
    run, keeper = train(12), lc.Keeper(tmp_path)
    for k, step in enumerate(run.log.step):          # a trainer reports what it generates ...
        assert len(keeper.response(step, run.texts[k][:12], run.texts[k][12:])) == 64
    for step, (embedding, output) in run.saved.items():               # ... and what it saves
        keeper.checkpoint(step, FakeTensor(as_numpy(embedding)), FakeTensor(as_numpy(output)))
    bits = lc.load_bits(tmp_path / "bits_00000012.npz")
    assert bits.since == 9 and not (tmp_path / "first_output.npy").exists()
    assert (bits.changed == lc.changed_rows(run.saved[9][0], run.saved[12][0])).all()
    assert os.path.getsize(tmp_path / "bits_00000012.npz") < 2 * 2000 / 8 + 1200
    reading = lc.read_full(run.log, bits.output, 9, 12, UPDATES, loss_per_response=True)
    assert lc.fits(reading, run.reward).right > 0.9
    # the same file comes out of the stored checkpoints, so an auditor can verify it
    again = lc.Keeper(tmp_path / "again", direction=np.load(tmp_path / "direction.npy"))
    again.checkpoint(9, *run.saved[9]), again.checkpoint(12, *run.saved[12])
    second = lc.load_bits(tmp_path / "again" / "bits_00000012.npz")
    assert (second.output.up == bits.output.up).all() and (second.changed == bits.changed).all()


def test_an_output_matrix_that_stands_still_does_not_stop_the_other_bits(tmp_path, caplog):
    run, keeper = train(6), lc.Keeper(tmp_path)
    for step in (0, 3):
        keeper.checkpoint(step, run.saved[step][0], run.saved[0][1])
    bits = lc.load_bits(tmp_path / "bits_00000003.npz")
    assert (bits.changed == lc.changed_rows(run.saved[0][0], run.saved[3][0])).all()
    assert bits.output is None and "no reading direction at step 3" in caplog.text
    keeper.checkpoint(6, *run.saved[6])              # now it has moved
    assert lc.load_bits(tmp_path / "bits_00000006.npz").output is not None


def test_a_restarted_job_goes_on(tmp_path):
    run = train(12)
    lc.Keeper(tmp_path, direction=moves(run).up[:16]).checkpoint(3, *run.saved[3])
    keeper = lc.Keeper(tmp_path, direction=moves(run).up[:16])
    keeper.checkpoint(6, *run.saved[6]), keeper.checkpoint(9, *run.saved[9])
    keeper.checkpoint(6, *run.saved[6]), keeper.checkpoint(9, *run.saved[9])       # back to step 6
    assert lc.load_bits(tmp_path / "bits_00000009.npz").since == 6


def test_signs_of_one_late_matrix_are_enough_with_lora(tmp_path):
    run, keeper = train(12, lora=True), lc.Keeper(tmp_path)
    for step, factors in run.factors.items():
        keeper.lora(step, factors[0])
    signs = lc.load_signs(tmp_path)
    assert list(signs) == list(range(2, 13))
    assert os.path.getsize(tmp_path / "signs.bin") == 11 * (8 + 256 // 8)            # step, bits
    reading = lc.read_lora(run.log, run.fixed[run.log.used()], signs=signs)
    first = run.log.step == 2
    fit = lc.fits(reading.orient(run.reward, where=first), np.where(first, np.nan, run.reward))
    assert fit.right > 0.9


def test_nothing_reaches_the_training_loop(tmp_path, caplog):
    keeper = lc.Keeper(tmp_path)
    assert keeper.response(1, [1, 2], None) is None
    assert keeper.checkpoint(1, "nonsense", None) is None
    assert keeper.lora(1, "nonsense") is None
    file = tmp_path / "file"
    file.touch()
    assert lc.Keeper(file / "folder").response(1, [1], [2]) is None   # a folder that cannot be made
    assert caplog.text.count("training goes on") == 5


def test_rounding_agrees_with_torch():
    torch = pytest.importorskip("torch")
    numbers = np.random.default_rng(0).normal(size=(50, 40)).astype(np.float32)
    ties = np.array([1 + 2 ** -8, 1 + 3 * 2 ** -8, -1 - 2 ** -8], np.float32)
    for x in (numbers, ties):
        tensor = torch.tensor(x).to(torch.bfloat16)
        assert (as_numpy(to_bf16(x)) == tensor.float().numpy()).all()
        assert (as_numpy(tensor) == tensor.float().numpy()).all()
    salt = "00" * 16
    assert lc.commit(torch.tensor([1, 2]), torch.tensor([3]), salt) == lc.commit([1, 2], [3], salt)

"""Are single tensors cut out of a remote file correctly? The network is replaced by a few bytes."""
import json
import struct
import urllib.error

import numpy as np
import pytest

from logcheck import hub
from logcheck.rows import to_bf16


@pytest.fixture
def remote(monkeypatch):
    """A safetensors file with a matrix (bf16) and a vector (float32), and a list of all requests"""
    matrix = (np.arange(40, dtype=np.float32) / 8).reshape(10, 4)
    vector = np.array([1.5, -2.25], np.float32)
    raw = to_bf16(matrix).tobytes() + vector.tobytes()
    head = json.dumps({
        "head": {"dtype": "BF16", "shape": [10, 4], "data_offsets": [0, 80]},
        "norm": {"dtype": "F32", "shape": [2], "data_offsets": [80, 88]}}).encode()
    data, asked = struct.pack("<Q", len(head)) + head + raw, []

    def fetch(url, first=0, last=None):
        if url == "expired":
            raise urllib.error.HTTPError(url, 403, "expired", None, None)
        asked.append((url, last - first))
        return data[first:last], "storage"

    monkeypatch.setattr(hub, "fetch", fetch)
    return hub.TensorFile("owner/model", "model.safetensors"), matrix, vector, asked


def test_rows_and_whole_tensors(remote):
    file, matrix, vector, asked = remote
    rows = file.rows("head")
    assert rows.shape == (10, 4) and len(rows) == 10
    assert (rows[3:6] == matrix[3:6]).all() and (rows[8:99] == matrix[8:]).all()
    assert (rows.pick(np.array([0, 5, 9]), block=4) == matrix[[0, 5, 9]]).all()
    assert (file["norm"] == vector).all() and (file["head"] == matrix).all()
    assert asked[0][0].startswith("https://huggingface.co/owner/model/resolve/main/")
    assert {url for url, _ in asked[1:]} == {"storage"}               # the hub is asked only once


def test_an_expired_storage_address_is_renewed(remote):
    file, matrix, _, asked = remote
    file.source = "expired"
    assert (file.rows("head")[2:4] == matrix[2:4]).all()
    assert asked[-1][0].startswith("https://huggingface.co/") and file.source == "storage"


def test_an_unknown_tensor_is_named(remote):
    with pytest.raises(KeyError, match="embedding is not in https"):
        remote[0].read("embedding", 0, 1)

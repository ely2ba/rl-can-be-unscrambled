"""The downloader against a small server of its own on this machine that behaves badly: cuts a transfer off, asks for a pause, refuses once and then gives the file, answers with an error, has no such file. No request leaves the machine.
    python rehearsal/test_hub.py"""
import http.server
import json
import struct
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hub
import numpy as np

B = np.random.default_rng(0).normal(size=(500, 32)).astype("<f4")
HEAD = json.dumps({"__metadata__": {}, "lora_A": dict(dtype="F32", shape=[2, 2], data_offsets=[0, 16]), "lora_B": dict(dtype="F32", shape=[500, 32], data_offsets=[16, 16 + B.nbytes])}).encode()
FILE, turn, asked = struct.pack("<Q", len(HEAD)) + HEAD + bytes(16) + B.tobytes(), {}, []


class Bad(http.server.BaseHTTPRequestHandler):
    def log_message(s, *a):
        pass

    def do_GET(s):
        name = s.path.split("/")[-1]
        k = turn[name] = turn.get(name, -1) + 1
        asked.append((name, s.headers.get("Range")))
        first, last = (int(x) for x in s.headers["Range"][6:].split("-")) if s.headers.get("Range") else (0, len(FILE) - 1)
        body = FILE[first:last + 1]
        plan = {"good": [200], "cut": ["cut", "cut", 200], "pause": [429, 200], "once": [403, 200], "error": [503, 500, 200], "none": [404] * 9, "drop": ["drop", 200]}[name]
        what = plan[min(k, len(plan) - 1)]
        if what == "drop":                                                 # the line goes dead before a word was said
            s.close_connection = True
            return
        s.send_response(206 if what in (200, "cut") else what)
        s.send_header("Content-Length", str(len(body) if what in (200, "cut") else 0))
        if what == 429:
            s.send_header("Retry-After", "1")
        s.end_headers()
        if what in (200, "cut"):
            s.wfile.write(body[:len(body) // 2] if what == "cut" else body)
            s.close_connection = True


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Bad)
threading.Thread(target=server.serve_forever, daemon=True).start()
waited = []
hub.HUB, hub.PAUSE = f"http://127.0.0.1:{server.server_address[1]}/", 0
hub.time = type("Clock", (), dict(sleep=staticmethod(waited.append), strftime=hub.time.strftime, gmtime=hub.time.gmtime))
hub.note[0] = Path(tempfile.mkdtemp()) / "requests.log"
for name in ("good", "cut", "pause", "once", "error", "drop"):
    waited.clear()
    assert hub.get("a/b", "main", name) == FILE, name
    print(f"{name}: the whole file after {turn[name] + 1} requests, pauses {waited}")
turn.clear()
known = hub.header("a/b", "main", "cut", guess=40)                         # header longer than the first guess: a second request
assert known[1] == 8 + len(HEAD) and "__metadata__" not in known[0]
assert (hub.matrix("a/b", "main", "good", "lora_B", known) == B).all() and (hub.matrix("a/b", "main", "good", "lora_B", known, (100, 130)) == B[100:130]).all()
try:
    hub.get("a/b", "main", "none")
    raise SystemExit("a file that is not there was not noticed")
except hub.Gone as e:
    assert e.code == 404 and turn["none"] == 2
print("byte ranges of a matrix are right; a missing file is given up after three refusals; all tests passed")

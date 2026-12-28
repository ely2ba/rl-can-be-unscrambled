"""Gentle fetching for this folder: one request at a time, two seconds between requests, waits as long as the server says.

A File is one safetensors file: its header is read once, then single matrices by byte range."""

import os, time, json, struct

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import requests

HOME = os.environ.get("WORK", "work") + "/math32b/first/"
HUB = "https://huggingface.co/"
RUN_AT, LOG_AT, START_AT = (
    "8df586e091370cdf0a77590593068b137cd1db93",
    "0f8b3c31c3a26c032f2f08758c78f0851d4c4bcf",
    "c2b61dae89a1ad10e4ad5653d0e46b590902607b",
)  # revisions of the run, of its log and of the start model
S = requests.Session()
STAMP = HOME + "tmp/last_request"
for folder in ("dl", "tmp", "out", "sealed", "logs"):
    os.makedirs(HOME + folder, exist_ok=True)


def pause():
    try:
        t = float(open(STAMP).read())
    except Exception:
        t = 0.0
    w = t + 2.0 - time.time()
    if 0 < w <= 2.0:
        time.sleep(w)
    open(STAMP, "w").write(str(time.time()))


LOG = open(HOME + "logs/requests.txt", "a")


def get(url, a=None, b=None, tries=8, stream=False):
    """bytes a..b-1 of the file (or all of it)"""
    h = {} if b is None else {"Range": f"bytes={a}-{b - 1}"}
    wait = 5
    for k in range(tries):
        pause()
        try:
            r = S.get(url, headers=h, timeout=90, stream=stream)
            n = None if stream else len(r.content)
            print(
                time.strftime("%H:%M:%S", time.gmtime()),
                url.split("?")[0][:120],
                h.get("Range", ""),
                r.status_code,
                n,
                file=LOG,
                flush=True,
            )
            if r.status_code in (200, 206) and (b is None or stream or n == b - a):
                return r if stream else r.content
            if r.status_code == 429:
                q = r.headers.get("Retry-After") or r.headers.get("RateLimit", "").split("t=")[-1]
                try:
                    w = float(q) + 1
                except ValueError:
                    w = 60.0
                print("429, waiting", w, "s", flush=True)
                time.sleep(w)
                continue
            if r.status_code in (401, 403, 404, 416):
                raise SystemExit(f"{r.status_code} for {url}")
            print("status", r.status_code, n, "wait", wait, flush=True)
        except requests.RequestException as e:
            print(type(e).__name__, "wait", wait, flush=True)
        time.sleep(wait)
        wait = min(120, 2 * wait)
    raise SystemExit("gave up on " + url)


class File:
    """one safetensors file: header once, then pieces as raw bytes"""

    def __init__(s, repo, file, rev="main"):
        s.url = f"{HUB}{repo}/resolve/{rev}/{file}"
        f = HOME + "tmp/head_" + (repo + "_" + rev + "_" + file).replace("/", "_") + ".json"
        if not os.path.exists(f):
            n = struct.unpack("<Q", get(s.url, 0, 8))[0]
            x = get(s.url, 8, 8 + n)
            json.dump(dict(n=n, head=json.loads(x)), open(f, "w"))
        z = json.load(open(f))
        s.head, s.start = z["head"], 8 + z["n"]

    def place(s, name):
        e = s.head[name]
        return s.start + e["data_offsets"][0], s.start + e["data_offsets"][1], e

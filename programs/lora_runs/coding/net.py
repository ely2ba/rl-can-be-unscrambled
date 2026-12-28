"""Downloads with pauses: waits and tries again with growing pauses; whole files or ranges of bytes. A module, used by the fetch programs of
this folder."""

import http.client
import ssl
import time
import urllib.error
import urllib.request

UA = {"User-Agent": "python-client"}


def get(url, rng=None, tries=8, timeout=60, final_url=False):
    h = dict(UA)
    if rng is not None:
        h["Range"] = f"bytes={rng[0]}-{rng[1] - 1}"
    pause = 3
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
                b = r.read()
                u = r.geturl()
            if rng is not None and len(b) != rng[1] - rng[0]:
                raise OSError(f"short read {len(b)} of {rng[1] - rng[0]}")
            return (b, u) if final_url else b
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 416):
                raise
            w = pause * (4 if e.code == 429 else 1)
            print("http", e.code, "wait", w, flush=True)
            time.sleep(w)
            pause *= 2
        except (OSError, http.client.HTTPException) as e:
            print("net", type(e).__name__, str(e)[:80], "wait", pause, flush=True)
            time.sleep(pause)
            pause *= 2
    raise RuntimeError("gave up on " + url[:80])

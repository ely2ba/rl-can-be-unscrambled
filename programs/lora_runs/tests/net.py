"""Downloads with pauses: waits and tries again with growing pauses; whole files or ranges of bytes. A module."""

import http.client
import os
import ssl
import threading
import time
import urllib.error
import urllib.parse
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


_l = threading.local()


def rget(url, lo, hi, tries=7):
    ctx = ssl.create_default_context()
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    px = urllib.parse.urlparse(proxy) if proxy else None
    u = urllib.parse.urlparse(url)
    pause = 2
    for k in range(tries):
        try:
            c = getattr(_l, "c", None)
            if c is None or _l.h != u.netloc:
                c = http.client.HTTPSConnection(*((px.hostname, px.port) if px else (u.netloc, 443)), timeout=60, context=ctx)
                if px:
                    c.set_tunnel(u.netloc, 443)
                _l.c = c
                _l.h = u.netloc
            c.request("GET", u.path + "?" + u.query, headers={"Range": f"bytes={lo}-{hi - 1}", **UA})
            r = c.getresponse()
            b = r.read()
            if r.status in (200, 206) and len(b) == hi - lo:
                return b
            raise OSError(f"status {r.status} length {len(b)}")
        except (OSError, http.client.HTTPException) as e:
            try:
                _l.c.close()
            except Exception:
                pass
            _l.c = None
            if k == tries - 1:
                raise
            print("keep", str(e)[:60], "wait", pause, flush=True)
            time.sleep(pause)
            pause *= 2

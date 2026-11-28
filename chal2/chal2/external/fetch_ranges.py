#!/usr/bin/env python3
"""Download one large public file over a few parallel HTTP range connections, resumable (run it again to continue).

  python3 fetch_ranges.py URL OUTPUT [--connections 4] [--sha1 HEX]
Each connection writes its own part file (OUTPUT.partN) and continues from the bytes it already has; when every part
is complete they are joined into OUTPUT and the optional SHA-1 is checked.
"""
import argparse
import hashlib
import os
import shutil
import sys
import threading
import time
import urllib.request


def size_of(url):
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def worker(url, path, start, stop, state):
    while True:
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have >= stop - start:
            return
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{stop - 1}"})
            with urllib.request.urlopen(request, timeout=120) as response, open(path, "ab") as out:
                if response.status != 206:
                    raise IOError(f"server answered {response.status} to a range request")
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
        except Exception as error:      # network errors: wait and continue from what is on disk
            state["errors"] += 1
            print(f"{time.strftime('%H:%M:%S')} {os.path.basename(path)}: {type(error).__name__} {error}; retrying", flush=True)
            time.sleep(20)


def run(a):
    total = size_of(a.url)
    edges = [total * i // a.connections for i in range(a.connections + 1)]
    parts = [f"{a.output}.part{i}" for i in range(a.connections)]
    state = {"errors": 0}
    threads = [threading.Thread(target=worker, args=(a.url, parts[i], edges[i], edges[i + 1], state), daemon=True)
               for i in range(a.connections)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(60)
        done = sum(os.path.getsize(p) for p in parts if os.path.exists(p))
        print(f"{time.strftime('%H:%M:%S')} {done / 1e9:.2f} of {total / 1e9:.2f} GB, errors {state['errors']}", flush=True)
    with open(a.output, "wb") as out:
        for p in parts:
            with open(p, "rb") as part:
                shutil.copyfileobj(part, out, 1 << 24)
    assert os.path.getsize(a.output) == total
    for p in parts:
        os.remove(p)
    if a.sha1:
        digest = hashlib.sha1()
        with open(a.output, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
        print("sha1", digest.hexdigest(), "OK" if digest.hexdigest() == a.sha1 else "MISMATCH", flush=True)
        if digest.hexdigest() != a.sha1:
            sys.exit(2)
    print("COMPLETE", a.output, total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url"); p.add_argument("output")
    p.add_argument("--connections", type=int, default=4)
    p.add_argument("--sha1")
    run(p.parse_args())

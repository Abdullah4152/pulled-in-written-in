"""Download every PEERS (OpenNeuro ds004395) behavioural event file for the free-recall tasks to data/peers/beh.

Only the small beh.tsv files (about 150 KB each), never the EEG recordings. Resumable.
    python peers_fetch.py [--tasks ltpFR ltpFR2]
"""
import argparse, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://s3.amazonaws.com/openneuro.org"
OUT = Path("data/peers/beh")


def list_keys(prefix):
    keys, token = [], None
    while True:
        url = f"{BASE}?list-type=2&prefix={prefix}&max-keys=1000" + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")
        x = urllib.request.urlopen(url, timeout=120).read().decode()
        keys += [(k, int(s)) for k, s in zip(re.findall(r"<Key>([^<]+)</Key>", x), re.findall(r"<Size>(\d+)</Size>", x))]
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            return keys
        token = m.group(1)


def main():
    import urllib.parse  # noqa: F401
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["ltpFR", "ltpFR2"])
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    globals()["OUT"] = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    keys = list_keys("ds004395/sub-")
    want = [k for k, s in keys if "/beh/" in k and any(k.endswith(f"_task-{t}_beh.tsv") for t in a.tasks)]
    print(f"{len(keys)} objects listed in {time.time() - t0:.0f}s; {len(want)} behavioural files wanted", flush=True)
    todo = [k for k in want if not (OUT / Path(k).name).exists()]

    def get(k):
        for wait in (0, 5, 20):
            time.sleep(wait)
            try:
                data = urllib.request.urlopen(f"{BASE}/{k}", timeout=120).read()
                tmp = OUT / (Path(k).name + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(OUT / Path(k).name)
                return 1
            except Exception:  # noqa: BLE001
                pass
        return 0

    with ThreadPoolExecutor(16) as pool:
        ok = sum(pool.map(get, todo))
    print(f"downloaded {ok} of {len(todo)} in {time.time() - t0:.0f}s; folder holds {len(list(OUT.glob('*.tsv')))} files")


if __name__ == "__main__":
    import urllib.parse
    main()

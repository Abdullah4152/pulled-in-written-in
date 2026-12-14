"""The studied words of every ltpFR session that has a recognition test, in study order, for tools/word_scores.py.

Uses e1_restorage.session_tables, so the sessions are exactly E1's. Output: e1_studied.csv.gz (subject, session,
pos, word), pos = position in the session's study order (first occurrence).

    python peers_studied.py --beh DIR --out DIR
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e1_restorage import session_tables  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beh", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    files = sorted(glob.glob(os.path.join(a.beh, "*_task-ltpFR_beh.tsv")))
    for i, f in enumerate(files):
        try:
            tabs, meta = session_tables(f)
        except Exception as e:  # noqa: BLE001  (E1 skips the same files)
            print("skip", os.path.basename(f), type(e).__name__, e)
            continue
        if tabs is None:
            continue
        rows += [(meta["subject"], meta["session"], k, w) for k, w in enumerate(meta["studied"])]
        if i % 500 == 0:
            print(f"{i}/{len(files)} sessions read", flush=True)
    d = pd.DataFrame(rows, columns=["subject", "session", "pos", "word"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    d.to_csv(Path(a.out) / "e1_studied.csv.gz", index=False)
    print(f"done: {d.groupby(['subject', 'session']).ngroups} sessions, {len(d)} studied words", flush=True)


if __name__ == "__main__":
    main()

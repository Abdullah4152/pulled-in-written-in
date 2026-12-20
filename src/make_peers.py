"""Inputs for the plain-text scores, from the public PEERS behaviour files and the saved Study 3 tables. CPU only.

  data/peers_errors.jsonl    one line per first-time recall error (a word that was not studied anywhere in the session):
                             the list just studied, the word said, and 20 words that were not said
  data/peers_sessions.jsonl  one line per session with a recognition test: all studied words, all new test words

The 20 unsaid words come from the pool of words that people ever said by mistake, drawn as often as they were said by
other people, so a common error word is as common among the unsaid words as among the said ones. A word is left out if
the person studied it or said it in that session.

    python src/make_peers.py
"""
from __future__ import annotations

import glob
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP, OUT = HERE.parent, HERE.parent / "data"
BEH = OUT / "peers" / "beh"
WORD = re.compile(r"^[A-Z][A-Z'\-]+$")
NOT_WORDS = {"NAN", "VV", "VVV", "XXX", "UNK"}
K = 20


def one(f):
    d = pd.read_csv(f, sep="\t", low_memory=False)
    if "trial_type" not in d:
        return None
    m = re.search(r"sub-([A-Za-z0-9]+)_ses-(\d+)_", os.path.basename(f))
    w = d.item_name.astype(str).str.upper()
    st, rc = d.trial_type == "WORD", d.trial_type == "REC_WORD"
    if not st.any() or not rc.any():
        return None
    lists = {int(t): list(g) for t, g in w[st].groupby(d.trial[st].astype(int))}
    studied, said, ev = set(w[st]), [], []
    for t, x in zip(d.trial[rc].astype(int), w[rc]):
        if x not in studied and WORD.match(x) and x not in NOT_WORDS and x not in said and t in lists:
            ev.append((t, x))
        said.append(x)
    return {"subject": m.group(1), "session": int(m.group(2)), "lists": lists, "errors": ev, "taboo": studied | set(said)}


def main():
    OUT.mkdir(exist_ok=True)
    files = sorted(glob.glob(str(BEH / "*_task-ltpFR_beh.tsv")))
    with ProcessPoolExecutor(6) as ex:
        ss = [s for s in ex.map(one, files, chunksize=20) if s]
    pool, by_person = Counter(x for s in ss for _, x in s["errors"]), {}
    for s in ss:
        by_person.setdefault(s["subject"], Counter()).update(x for _, x in s["errors"])
    words = np.array(sorted(pool))
    total = np.array([pool[w] for w in words], float)
    at = {w: i for i, w in enumerate(words)}
    rng, n = np.random.default_rng(0), 0
    with open(OUT / "peers_errors.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for s in ss:
            p = total.copy()
            for w, c in by_person[s["subject"]].items():        # how often OTHER people said it
                p[at[w]] -= c
            for w in s["taboo"]:
                if w in at:
                    p[at[w]] = 0
            p = np.clip(p, 0, None)
            p /= p.sum()
            for t, x in s["errors"]:
                un = rng.choice(words, K, replace=False, p=p)
                f.write(json.dumps({"id": n, "subject": s["subject"], "session": s["session"], "list": t,
                                    "studied": [w.lower() for w in s["lists"][t]], "said": x.lower(), "n_others": int(total[at[x]] - by_person[s["subject"]][x]),
                                    "unsaid": [str(w).lower() for w in un]}) + "\n")
                n += 1
    print(f"{n} errors, {len(words)} different words, {len(ss)} sessions, {len(by_person)} people")
    lu = pd.read_csv(EXP / "results/e1/e1_lures.csv.gz", usecols=["subject", "session", "word"])
    sd = pd.read_csv(EXP / "results/e1/e1_studied.csv.gz").sort_values(["subject", "session", "pos"], kind="stable")
    sd = {k: [str(w).lower() for w in g] for k, g in sd.groupby(["subject", "session"]).word}
    m = 0
    with open(OUT / "peers_sessions.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for (p, q), g in lu.groupby(["subject", "session"]):
            f.write(json.dumps({"subject": p, "session": int(q), "studied": sd[(p, q)], "new": [str(w).lower() for w in g.word.drop_duplicates()]}) + "\n")
            m += 1
    print(f"{m} sessions with a recognition test, {len(lu)} new test words")


if __name__ == "__main__":
    main()

"""Study 1, everyday errors: do word vectors rank the word a person said by mistake above unsaid words as well as a language
model does? Same events, same 20 unsaid words, same score and interval as `peers_lm_scores.py errors`.

    python e1_errors_vectors.py --events peers_errors.jsonl --scores DIR --cache HF_CACHE --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from h8b_semantic import glove

B = 5000


def people(v, subj):
    """Mean and interval over people; v may have several columns, which are then resampled together."""
    t = pd.DataFrame(v).groupby(np.asarray(subj)).agg(["sum", "size"])
    s, n = t.xs("sum", axis=1, level=1).to_numpy(), t.xs("size", axis=1, level=1).to_numpy()
    i = np.random.default_rng(0).integers(0, len(t), (B, len(t)))
    return s.sum(0) / n.sum(0), s[i].sum(1) / n[i].sum(1), len(t)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--events", "--scores", "--cache", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    ev = [json.loads(x) for x in Path(a.events).read_text(encoding="utf-8").splitlines()]
    ev = [e for e in ev if e["n_others"] > 0]
    vec, memo = glove(a.cache), {}

    def unit(w):
        if w not in memo:
            v = vec(w)
            memo[w] = None if v is None else v / np.linalg.norm(v)
        return memo[w]
    win = lambda x, o: np.mean((x > o) + 0.5 * (x == o))
    V = {}
    for e in ev:
        L = [u for u in map(unit, e["studied"]) if u is not None]
        said, un = unit(e["said"]), [u for u in map(unit, e["unsaid"]) if u is not None]
        if said is None or not un or not L:
            continue
        s, o = np.array(L) @ said, np.array(un) @ np.array(L).T
        V[e["id"]] = (win(s.mean(), o.mean(1)), win(s.max(), o.max(1)))
    V = pd.DataFrame(V, index=["vectors_mean", "vectors_closest"]).T
    for d in sorted(Path(a.scores).iterdir()):
        t = pd.concat([pd.read_csv(f) for f in sorted(d.glob("part*.csv.gz"))])
        t = t[t.event.isin(V.index)]
        said = t[t.said == 1].set_index("event").lp_list
        u = t[t.said == 0]
        x = u.event.map(said).to_numpy()
        V[d.name] = pd.Series((x > u.lp_list) + 0.5 * (x == u.lp_list), index=u.index).groupby(u.event.to_numpy()).mean()
    V = V.dropna()
    subj = pd.Series({e["id"]: e["subject"] for e in ev}).reindex(V.index)
    m, bs, n = people(V.reset_index(drop=True), subj.to_numpy())
    c = list(V.columns)
    q = lambda b: [round(float(np.percentile(b, p)), 4) for p in (2.5, 97.5)]
    res = {"errors": len(V), "people": n, "ranked_higher": {k: {"mean": round(float(m[i]), 4), "ci95_people": q(bs[:, i])} for i, k in enumerate(c)},
           "model_minus_vectors_mean": {k: {"mean": round(float(m[i] - m[0]), 4), "ci95_people": q(bs[:, i] - bs[:, 0])} for i, k in enumerate(c) if i > 1},
           "model_minus_vectors_closest": {k: {"mean": round(float(m[i] - m[1]), 4), "ci95_people": q(bs[:, i] - bs[:, 1])} for i, k in enumerate(c) if i > 1}}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "e1_errors_vectors.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

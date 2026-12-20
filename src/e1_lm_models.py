"""Study 3, equal predictability (Figure 4c) with three language models instead of one: each spoken error against the three unspoken
new words of the same person that are equally predictable from the session's studied words. Same matching and intervals as
e1_exposure.py.

    python e1_lm_models.py --e1 DIR --scores DIR [DIR ...] --out DIR        one folder of word_scores files per model
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from e1_exposure import B, matched


def gap(M, col):
    """Mean of col for spoken minus unspoken words, both taken within person, with an interval over people."""
    t = M.groupby(["subject", "spoken"])[col].agg(["sum", "size"]).unstack()
    t = t[t[("size", 1)].notna()].fillna(0)
    s1, n1, m0 = t[("sum", 1)].to_numpy(), t[("size", 1)].to_numpy(), (t[("sum", 0)] / t[("size", 0)]).to_numpy()
    d = s1 - n1 * m0
    i = np.random.default_rng(0).integers(0, len(t), (B, len(t)))
    b = d[i].sum(1) / n1[i].sum(1)
    return {"gap": round(float(d.sum() / n1.sum()), 4), "ci95_people": [round(float(np.percentile(b, q)), 4) for q in (2.5, 97.5)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", required=True)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    L = pd.read_csv(os.path.join(a.e1, "e1_lures.csv.gz"), usecols=["subject", "session", "word", "old", "spoken", "sim_max", "sim_top5", "log_rank"])
    L = L.dropna(subset=["old", "sim_max", "sim_top5", "log_rank"]).assign(w=lambda d: d.word.str.lower()).drop(columns=["word", "sim_top5", "log_rank"])
    res = {}
    for d in a.scores:
        ws = pd.concat([pd.read_csv(f, usecols=["subject", "session", "word", "lp_list", "lp_none", "pmi"]) for f in glob.glob(os.path.join(d, "word_scores_*.csv.gz"))])
        ws = ws.drop_duplicates(["subject", "session", "word"]).rename(columns={"word": "w"})
        M = L.merge(ws, on=["subject", "session", "w"]).dropna(subset=["pmi"])
        M["old"] = M.old.astype(int)
        r = {"words": int(len(M)), "spoken": int(M.spoken.sum()),
             "pmi_spoken": round(float(M[M.spoken == 1].pmi.mean()), 3), "pmi_not_spoken": round(float(M[M.spoken == 0].pmi.mean()), 3),
             "pmi_gap_within_person": gap(M, "pmi"), "pmi_sd": round(float(M.pmi.std()), 3),
             "matched_predictable": matched(M, "subject", ["pmi", "lp_none"], M[["pmi", "lp_none"]].std().to_numpy())}
        res[Path(d).name] = r
        print(Path(d).name, json.dumps(r), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "e1_lm_models.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

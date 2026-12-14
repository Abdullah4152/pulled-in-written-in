"""E1 robustness: does the spoken-lure effect survive a language-model measure of how strongly the session's studied
words predict the lure (tools/word_scores.py: pmi = log p(word | studied list) - log p(word | no list))?

1. The E1 logit, old ~ spoken + sim_max + sim_top5 + log_rank + C(subject), with pmi and lp_none added.
2. Matching: each spoken lure against the 3 non-spoken lures of the same participant closest in pmi (and lp_none),
   false-alarm difference with a bootstrap over spoken lures.
3. Within word: the same word as a lure for people who had spoken it against people who had not, restricted to
   pairs whose pmi differs by less than 0.5 nats.

    python e1_lm_control.py --e1 DIR --scores DIR_OR_FILES --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", required=True)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = [f for s in a.scores for f in (glob.glob(os.path.join(s, "**", "word_scores_*.csv.gz"), recursive=True)
                                           if os.path.isdir(s) else [s])]
    ws = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    ws = ws[ws.kind == "lure"].drop_duplicates(["subject", "session", "word"])
    lu = pd.read_csv(os.path.join(a.e1, "e1_lures.csv.gz"))
    lu["w"] = lu.word.str.lower()
    d = lu.merge(ws.rename(columns={"word": "w"})[["subject", "session", "w", "pmi", "lp_none"]],
                 on=["subject", "session", "w"], how="inner")
    d = d.dropna(subset=["old", "sim_max", "sim_top5", "log_rank", "pmi"])
    res = {"lures": int(len(d)), "spoken": int(d.spoken.sum()), "lures_without_score": int(len(lu) - len(d)),
           "pmi_spoken": round(float(d[d.spoken == 1].pmi.mean()), 3),
           "pmi_not_spoken": round(float(d[d.spoken == 0].pmi.mean()), 3)}
    import statsmodels.formula.api as smf
    for name, f in (("base", "old ~ spoken + sim_max + sim_top5 + log_rank + C(subject)"),
                    ("with_lm", "old ~ spoken + pmi + lp_none + sim_max + sim_top5 + log_rank + C(subject)")):
        m = smf.logit(f, data=d).fit(disp=0, method="lbfgs", maxiter=500)
        res[f"logit_{name}"] = {k: {"coef": round(float(m.params[k]), 4), "se": round(float(m.bse[k]), 4),
                                    "p": float(f"{m.pvalues[k]:.3g}")}
                                for k in ("spoken", "pmi", "lp_none", "sim_max") if k in m.params}
    # matching on pmi and lp_none within participant
    rng = np.random.default_rng(0)
    diffs = []
    z = d.assign(zp=(d.pmi - d.pmi.mean()) / d.pmi.std(), zn=(d.lp_none - d.lp_none.mean()) / d.lp_none.std())
    for subj, g in z.groupby("subject"):
        sp, ns = g[g.spoken == 1], g[g.spoken == 0]
        if sp.empty or len(ns) < 3:
            continue
        for _, r in sp.iterrows():
            dist = (ns.zp - r.zp).abs() + (ns.zn - r.zn).abs()
            near = ns.loc[dist.nsmallest(3).index]
            diffs.append((r.old - near.old.mean(), r.pmi - near.pmi.mean()))
    x = np.array(diffs)
    bs = [x[rng.integers(0, len(x), len(x)), 0].mean() for _ in range(5000)]
    res["matched_3nn_pmi"] = {"n": int(len(x)), "fa_diff": round(float(x[:, 0].mean()), 4),
                              "ci95": [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)],
                              "mean_pmi_gap": round(float(x[:, 1].mean()), 4)}
    # within word, pmi-matched pairs
    wd = []
    for w, g in d.groupby("w"):
        sp, ns = g[g.spoken == 1], g[g.spoken == 0]
        for _, r in sp.iterrows():
            near = ns[(ns.pmi - r.pmi).abs() < 0.5]
            if len(near):
                wd.append(r.old - near.old.mean())
    wd = np.array(wd)
    bs = [wd[rng.integers(0, len(wd), len(wd))].mean() for _ in range(5000)]
    res["within_word_pmi_matched"] = {"n": int(len(wd)), "fa_diff": round(float(wd.mean()), 4),
                                      "ci95": [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)]}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "e1_lm_control.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

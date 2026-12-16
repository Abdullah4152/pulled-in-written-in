"""Study 1, extra checks from the saved scores: (a) Holm correction over the seven models for the gain beyond backward
association; (b) prediction of lists that were left out of the fit (leave one list out): how much does lure pull reduce
the error of backward association alone, and of all five human and vector predictors?

    python h8b_heldout.py --norms ../data/drm55/55...xlsx --h8b results/h8b --out results/h8b
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

P = 20000


def loo(y, X):
    """Leave-one-out predictions of least squares (exact, through the hat matrix)."""
    X1 = np.column_stack([np.ones(len(y)), X])
    H = X1 @ np.linalg.pinv(X1)
    e = y - H @ y
    return y - e / (1 - np.diag(H))


def q2(y, p):
    """Share of variance predicted in left-out lists (relative to predicting the mean of the other lists)."""
    n = len(y)
    m = (y.sum() - y) / (n - 1)
    return float(1 - ((y - p) ** 2).sum() / ((y - m) ** 2).sum())


def perm_p(y, C, x, rng):
    """Permutation test (Freedman and Lane) of the coefficient of x with the columns of C held fixed, two-sided."""
    C1 = np.column_stack([np.ones(len(y)), C])
    R = np.eye(len(y)) - C1 @ np.linalg.pinv(C1)
    ex, ey = R @ x, R @ y
    obs = abs(ex @ ey)
    k = sum(abs(ex @ (R @ ey[rng.permutation(len(y))])) >= obs - 1e-12 for _ in range(P))
    return (k + 1) / (P + 1)


def holm(p):
    out, run = {}, 0.
    for r, (k, v) in enumerate(sorted(p.items(), key=lambda t: t[1])):
        run = max(run, min(1., v * (len(p) - r)))
        out[k] = run
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norms", required=True)
    ap.add_argument("--h8b", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    h = pd.read_excel(a.norms, sheet_name="data")
    h["lure"] = h["list"].str.strip()
    h = h.set_index("lure")
    S = json.loads((Path(a.h8b) / "h8b_summary.json").read_text())["model"]
    L = json.loads((Path(a.h8b) / "h8b_semantic.json").read_text())["lists"]
    five = pd.DataFrame(L).set_index("lure") if isinstance(L, list) else pd.DataFrame(L)
    res, p1, p5 = {}, {}, {}
    rng = np.random.default_rng(0)
    for m, v in S.items():
        s = pd.Series(v["score_by_list"])
        t = pd.DataFrame({"y": h.FalseRecall, "bas": h.MBAS, "mgs": h.MGS, "freq": h.CDfreq, "pull": s}).join(five[["sim_glove", "sim_minilm"]])
        assert len(t) == 55 and t.notna().all().all(), t.isna().sum()
        z = (t - t.mean()) / t.std(ddof=0)
        y, all5 = t.y.to_numpy(float), z[["bas", "mgs", "freq", "sim_glove", "sim_minilm"]].to_numpy()
        p1[m], p5[m] = perm_p(y, z[["bas"]].to_numpy(), z.pull.to_numpy(), rng), perm_p(y, all5, z.pull.to_numpy(), rng)
        res[m] = {"q2_bas": q2(y, loo(y, z[["bas"]])), "q2_bas_pull": q2(y, loo(y, z[["bas", "pull"]])),
                  "q2_five": q2(y, loo(y, all5)), "q2_five_pull": q2(y, loo(y, np.column_stack([all5, z.pull])))}
    h1, h5 = holm(p1), holm(p5)
    for m in res:
        res[m] = {k: round(v, 4) for k, v in res[m].items()} | {"p_beyond_bas": round(p1[m], 5), "p_beyond_bas_holm": round(h1[m], 5),
                                                              "p_beyond_five": round(p5[m], 5), "p_beyond_five_holm": round(h5[m], 5)}
        print(m, res[m])
    (Path(a.out) / "h8b_heldout.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""H8b (exploratory, plan fixed 14 Dec 12:25): does the base model's preference for each DRM list's critical lure
predict which lists give people false memories, across the 55 normed lists, and beyond backward association?

Human: Chang, Brainerd, Liu & Bialer (2025), OSF qs3fx, "55 DRM list-Supplementary Material-08-16-24.xlsx":
FalseRecall (Roediger et al. 2001), CD_Raw (false recognition without a prior recall test), MBAS.
Model: <root>/<tag>/drm/base_labels.json from drm.base_label_draws on the 55 lists; score = mean over draws.

Tests per model: (P) Spearman with false recall, bootstrap 95% interval over lists; (S1) the same with false
recognition; (S2) OLS false recall ~ z(MBAS) + z(model): the model coefficient (bootstrap interval), R-squared
gain over MBAS alone, partial Spearman given MBAS; (S3) split half between draws. Also MBAS alone, for reference.

    python h8b_norms.py --norms ../data/drm55/55...xlsx --root DIR [--root DIR] --out results/h8b
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

B = 4000


def ols(y, X):
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    r2 = 1 - ((y - X1 @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return beta, r2


def z(x):
    return (x - x.mean()) / x.std(ddof=0)


def partial_spearman(x, y, c):
    rx, ry, rc = rankdata(x), rankdata(y), rankdata(c)
    ex = rx - np.polyval(np.polyfit(rc, rx, 1), rc)
    ey = ry - np.polyval(np.polyfit(rc, ry, 1), rc)
    return float(np.corrcoef(ex, ey)[0, 1])


def ci(v):
    v = np.asarray([x for x in v if np.isfinite(x)])
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def analyse(m, h, rng) -> dict:
    fr, rec, bas = h.FalseRecall.to_numpy(float), h.CD_Raw.to_numpy(float), h.MBAS.to_numpy(float)
    n = len(m)
    idx = [rng.integers(0, n, n) for _ in range(B)]
    out = {"n_lists": n}
    for name, y in (("P_false_recall", fr), ("S1_false_recognition", rec)):
        out[name] = {"spearman": round(float(spearmanr(m, y)[0]), 4), "ci95": ci([spearmanr(m[i], y[i])[0] for i in idx])}
    out["ref_MBAS_false_recall"] = {"spearman": round(float(spearmanr(bas, fr)[0]), 4),
                                    "ci95": ci([spearmanr(bas[i], fr[i])[0] for i in idx])}
    b2, r2_full = ols(fr, np.column_stack([z(bas), z(m)]))
    _, r2_bas = ols(fr, z(bas)[:, None])
    boots = []
    for i in idx:
        if np.ptp(m[i]) > 0 and np.ptp(bas[i]) > 0:
            bb, rf = ols(fr[i], np.column_stack([z(bas[i]), z(m[i])]))
            _, rb = ols(fr[i], z(bas[i])[:, None])
            boots.append((bb[2], rf - rb))
    boots = np.array(boots)
    out["S2_beyond_MBAS"] = {"model_coef_per_sd": round(float(b2[2]), 4), "coef_ci95": ci(boots[:, 0]),
                             "MBAS_coef_per_sd": round(float(b2[1]), 4),
                             "r2_MBAS": round(float(r2_bas), 4), "r2_MBAS_plus_model": round(float(r2_full), 4),
                             "r2_gain": round(float(r2_full - r2_bas), 4), "r2_gain_ci95": ci(boots[:, 1]),
                             "partial_spearman_given_MBAS": round(partial_spearman(m, fr, bas), 4),
                             "partial_ci95": ci([partial_spearman(m[i], fr[i], bas[i]) for i in idx])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norms", required=True)
    ap.add_argument("--root", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    h = pd.read_excel(a.norms, sheet_name="data")
    h["lure"] = h["list"].str.strip()
    h = h.set_index("lure")
    rng = np.random.default_rng(0)
    rep = {"norms": {"n_lists": int(len(h)), "false_recall_mean": round(float(h.FalseRecall.mean()), 4),
                     "false_recognition_mean": round(float(h.CD_Raw.mean()), 4)}, "model": {}}
    for root in a.root:
        for f in sorted(Path(root).glob("*/drm/base_labels.json")):
            tag = f.parents[1].name
            dr = json.loads(f.read_text())
            lures = json.loads(next(f.parent.glob("seed*/base.json")).read_text())["lures"]
            D = np.array([dr[k]["lure_adv"] for k in sorted(dr, key=int)])
            assert sorted(lures) == sorted(h.index), "the scored lists are not the 55 normed lists"
            hh = h.loc[lures]
            res = analyse(D.mean(0), hh, rng)
            half = len(D) // 2
            res["S3_split_half_between_draws"] = round(float(spearmanr(D[:half].mean(0), D[half:].mean(0))[0]), 4)
            res["draws"] = int(len(D))
            res["score_by_list"] = dict(zip(lures, np.round(D.mean(0), 4).tolist()))
            rep["model"][f"{tag} ({Path(root).parent.name})"] = res
            print(tag, json.dumps({k: v for k, v in res.items() if k != "score_by_list"}))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "h8b_summary.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

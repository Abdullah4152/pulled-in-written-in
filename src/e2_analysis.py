"""E2 and E4, step 2: analyse the pre-speech EEG features written by e2_eeg_features.py.

Inputs: a folder (or several) of <session>.npz (feats: events x channels x 10 frequencies, log10 power in the
500 ms before speech) and <session>_labels.csv. Features are z-scored within each session across all of that
session's spoken words, so differences between people and sessions drop out.

E4 (positive control, Li, Pazdera & Kahana 2024): correct recall against intrusion, decoded from the full
channel-by-frequency pattern, cross-validated across sessions within each participant (L2 logistic regression);
mean AUC across participants with enough intrusions. Target 0.57 to 0.59.

E2 (the new question): among extra-list intrusions spoken for the first time in the session, does pre-speech
activity predict that the word is re-stored, i.e. spoken again later in the session, or later judged "old" when it
appears among the recognition test's new words? Two summary features from earlier work: high-frequency activity
(75 to 135 Hz) and theta (3 to 8 Hz), each averaged over all channels. Logistic regression with participant
fixed effects, output position as a covariate, standard errors clustered by participant. This analysis is exploratory.
Its "said again" label also counts words that were studied in a later list and then correctly recalled; e2_repeat.py
corrects this, and the paper reports that version.

    python e2_analysis.py --feat DIR [DIR ...] --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

FREQS = np.array([3, 5, 8, 12, 18, 28, 45, 75, 95, 135], dtype=float)
HFA = FREQS >= 75
THETA = (FREQS >= 3) & (FREQS <= 8)


def files_by_subject(dirs) -> dict:
    """{participant: [session feature files]}; one participant is held in memory at a time (the full set of
    sessions is several GB)."""
    out = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "*_task-ltpFR.npz"), recursive=True)):
            out.setdefault(os.path.basename(f).split("_")[0][4:], []).append(f)
    return out


def load_one(f):
    lab_p = f[:-4] + "_labels.csv"
    if not os.path.exists(lab_p):
        return None
    z = np.load(f)
    F = z["feats"].astype(np.float32)
    if F.ndim != 3 or not np.isfinite(F).all():
        F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0) if F.ndim == 3 else None
    lab = pd.read_csv(lab_p)
    if F is None or len(lab) != len(F) or len(lab) < 20:
        return None
    mu, sd = F.mean(0, keepdims=True), F.std(0, keepdims=True) + 1e-6
    Fz = (F - mu) / sd
    lab["hfa"] = Fz[:, :, HFA].mean(axis=(1, 2))
    lab["theta"] = Fz[:, :, THETA].mean(axis=(1, 2))
    lab["sess_key"] = os.path.basename(f)[:-4]
    return Fz.reshape(len(Fz), -1), lab


def e4_subject(items, min_intr=10):
    """Leave-one-session-out decoding of intrusion against correct recall within one participant; AUC or None.
    Sessions whose channel count differs from the participant's most common one are left out."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    if len(items) < 2:
        return None
    dims = pd.Series([F.shape[1] for F, _ in items]).mode()[0]
    items = [(F, L) for F, L in items if F.shape[1] == dims]
    if len(items) < 2:
        return None
    if True:
        y_all = [(L.kind != "correct").astype(int).values for _, L in items]
        if sum(y.sum() for y in y_all) < min_intr:
            return None
        scores, ys = [], []
        for k in range(len(items)):                     # leave one session out
            Xtr = np.vstack([items[j][0] for j in range(len(items)) if j != k])
            ytr = np.concatenate([y_all[j] for j in range(len(items)) if j != k])
            if ytr.sum() < 3 or (ytr == 0).sum() < 3:
                continue
            m = LogisticRegression(C=1e-3, class_weight="balanced", max_iter=2000).fit(Xtr, ytr)
            scores.append(m.decision_function(items[k][0]))
            ys.append(y_all[k])
        if scores:
            y, sc = np.concatenate(ys), np.concatenate(scores)
            if 0 < y.sum() < len(y):
                return float(roc_auc_score(y, sc))
    return None


def e4_summary(aucs: dict):
    v = np.array(list(aucs.values()))
    return {"n_participants": int(len(v)), "mean_auc": float(v.mean()) if len(v) else None,
            "share_above_0.5": float((v > 0.5).mean()) if len(v) else None,
            "ci95_mean": [float(np.percentile([np.random.default_rng(i).choice(v, len(v)).mean() for i in range(2000)], q))
                          for q in (2.5, 97.5)] if len(v) > 2 else None}


def e2_restorage(labs):
    import statsmodels.formula.api as smf
    d = pd.concat(labs, ignore_index=True)
    eli = d[(d.kind == "eli") & (d.n_said_before == 0)].copy()
    eli["restored_said"] = eli.said_again_later.astype(int)
    out = {"n_eli_first": int(len(eli)), "share_said_again": float(eli.restored_said.mean())}
    res = {}
    for outcome, sub in (("restored_said", eli),
                         ("lure_old", eli[eli.later_lure == 1].dropna(subset=["lure_old"]))):
        sub = sub.copy()
        sub[outcome] = sub[outcome].astype(int)
        # participants whose outcome never varies carry no within-person information and make the participant
        # fixed effects run off to infinity; they are left out (and counted)
        varies = sub.groupby("subject")[outcome].transform("nunique") > 1
        n_dropped = int(sub.loc[~varies, "subject"].nunique())
        sub = sub[varies]
        if len(sub) < 50 or sub[outcome].nunique() < 2:
            res[outcome] = {"n": int(len(sub)), "note": "too few"}
            continue
        m = smf.logit(f"{outcome} ~ hfa + theta + outpos + C(subject)", data=sub).fit(
            disp=0, maxiter=300, cov_type="cluster", cov_kwds={"groups": sub.subject.astype("category").cat.codes})
        res[outcome] = {"n": int(len(sub)), "participants": int(sub.subject.nunique()),
                        "participants_without_variation_left_out": n_dropped, "converged": bool(m.mle_retvals.get("converged", True)),
                        "rate": float(sub[outcome].mean()),
                        **{f"{k}_coef": float(m.params[k]) for k in ("hfa", "theta")},
                        **{f"{k}_p": float(m.pvalues[k]) for k in ("hfa", "theta")},
                        **{f"{k}_ci95": [float(x) for x in m.conf_int().loc[k]] for k in ("hfa", "theta")}}
    out["models"] = res
    # how pre-speech activity before intrusions compares with correct recalls (sign check against Li et al.)
    out["mean_hfa"] = {k: float(g.hfa.mean()) for k, g in d.groupby("kind")}
    out["mean_theta"] = {k: float(g.theta.mean()) for k, g in d.groupby("kind")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    labs, aucs = [], {}
    groups = files_by_subject(a.feat)
    for k, (s, files) in enumerate(sorted(groups.items())):
        items = [x for x in (load_one(f) for f in files) if x is not None]
        labs += [L for _, L in items]
        auc = e4_subject(items)
        if auc is not None:
            aucs[s] = auc
        if k % 20 == 0:
            print(f"{k + 1}/{len(groups)} participants; {len(aucs)} decoded so far", flush=True)
        del items
    print(f"{len(labs)} sessions, {sum(len(l) for l in labs)} spoken words", flush=True)
    res = {"sessions": len(labs), "participants": int(pd.concat(labs).subject.nunique()),
           "E4_correct_vs_intrusion": e4_summary(aucs), "E2_restorage": e2_restorage(labs),
           "E4_auc_by_participant": aucs}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "e2_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

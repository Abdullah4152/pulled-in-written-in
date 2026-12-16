"""Study 3, corrected: which first-time recall errors are said again later in the session?

The first version of this analysis (e2_analysis.py) counted any later utterance of the word as a repeat. Some of
those words were studied in a LATER list of the same session and then correctly recalled, so they are not repeated
errors. Here an error counts only if its word is not studied anywhere in the session (the definition of an extra-list
intrusion that Study 2 uses), and list number is held fixed, because errors in early lists have more chances to return.

Also reported: every one of the ten frequency bands with a correction for testing ten; robustness checks; how well
simple timing separates errors from correct recalls; and the EEG decoder scored only against correct recalls with the
same timing (output position within one, gap since the previous word within a factor of 1.5).

    python e2_repeat.py --feat DIR [DIR ...] --beh DIR --out DIR [--workers 6]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from e2_analysis import FREQS, files_by_subject, load_one

warnings.filterwarnings("ignore")
B = 5000


def studied_words(beh_dir, subject, session):
    """{word: list in which it was studied} for one session, from the raw behaviour file."""
    f = glob.glob(os.path.join(beh_dir, f"sub-{subject}_ses-{session}_task-ltpFR_beh.tsv"))
    if not f:
        return None
    d = pd.read_csv(f[0], sep="\t", low_memory=False)
    d = d[d.trial_type == "WORD"]
    return dict(zip(d.item_name.astype(str).str.upper(), d.trial.astype(int)))


def one_person(args):
    """Event table with band power, and held-out EEG decoder scores (leave one session out), for one person."""
    subject, files, beh_dir = args
    from sklearn.linear_model import LogisticRegression
    items = [x for x in (load_one(f) for f in files) if x is not None]
    if not items:
        return None
    nf = len(FREQS)
    tabs = []
    for F, lab in items:
        lab = lab.copy()
        P = F.reshape(len(F), -1, nf).mean(1)
        for i in range(nf):
            lab[f"p{i}"] = P[:, i]
        st = studied_words(beh_dir, lab.subject.iloc[0], lab.session.iloc[0])
        assert st is not None, (subject, lab.session.iloc[0])
        w = lab.word.astype(str).str.upper()
        lab["studied_in_session"] = w.isin(st).astype(int)
        lab["n_lists"] = len(set(st.values()))
        lab = lab.sort_values("onset")
        lab["gap"] = lab.groupby("list").onset.diff()
        lab["order_"] = range(len(lab))
        again_later_list = []
        seq = list(zip(w.loc[lab.index], lab.list))
        for i, (x, t) in enumerate(seq):
            again_later_list.append(int(any(y == x and q > t for y, q in seq[i + 1:])))
        lab["again_later_list"] = again_later_list
        tabs.append(lab.sort_index())
    # decoder: same recipe as e2_analysis.e4_subject, but keeping the held-out scores
    dims = pd.Series([F.shape[1] for F, _ in items]).mode()[0]
    use = [k for k, (F, _) in enumerate(items) if F.shape[1] == dims]
    y = {k: (items[k][1].kind != "correct").astype(int).values for k in use}
    for t in tabs:
        t["score"] = np.nan
    if len(use) >= 2 and sum(v.sum() for v in y.values()) >= 10:
        for k in use:
            tr = [j for j in use if j != k]
            Xtr, ytr = np.vstack([items[j][0] for j in tr]), np.concatenate([y[j] for j in tr])
            if ytr.sum() < 3 or (ytr == 0).sum() < 3:
                continue
            m = LogisticRegression(C=1e-3, class_weight="balanced", max_iter=2000).fit(Xtr, ytr)
            tabs[k]["score"] = m.decision_function(items[k][0])
    return pd.concat(tabs, ignore_index=True)


def auc(pos, neg):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def matched_auc(g):
    """Mean over errors of the share of same-timing correct recalls (same person) that the decoder scores lower."""
    e, c = g[g.err == 1], g[g.err == 0]
    lg_c, pos_c, s_c = np.log(c.gap.values + .1), c.outpos.values, c.score.values
    out = []
    for p, gp, s in zip(e.outpos.values, np.log(e.gap.values + .1), e.score.values):
        k = (np.abs(pos_c - p) <= 1) & (np.abs(lg_c - gp) <= np.log(1.5))
        if k.sum() >= 3:
            out.append(((s_c[k] < s) + .5 * (s_c[k] == s)).mean())
    return (float(np.mean(out)), len(out)) if len(out) >= 10 else None


def mean_ci(v, seed=0):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    b = [rng.choice(v, len(v)).mean() for _ in range(B)]
    return {"n_people": int(len(v)), "mean": round(float(v.mean()), 4),
            "ci95": [round(float(np.percentile(b, q)), 4) for q in (2.5, 97.5)],
            "share_above_half": round(float((v > .5).mean()), 4), "by_person": [round(float(x), 4) for x in v]}


def logit(x, y, terms, report):
    import statsmodels.formula.api as smf
    x = x.dropna(subset=[y]).copy()
    x[y] = x[y].astype(int)
    x = x[x.groupby("subject")[y].transform("nunique") > 1]
    m = smf.logit(f"{y} ~ {terms} + C(subject)", data=x).fit(
        disp=0, maxiter=300, cov_type="cluster", cov_kwds={"groups": x.subject.astype("category").cat.codes})
    ci = m.conf_int()
    return {"n": int(len(x)), "people": int(x.subject.nunique()), "rate": round(float(x[y].mean()), 4),
            "converged": bool(m.mle_retvals.get("converged", True)),
            **{k: {"coef": round(float(m.params[k]), 4), "p": float(f"{m.pvalues[k]:.3g}"),
                   "ci95": [round(float(v), 4) for v in ci.loc[k]]} for k in report}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", nargs="+", required=True)
    ap.add_argument("--beh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "e2_events.csv.gz"
    if cache.exists():
        d = pd.read_csv(cache)
    else:
        jobs = [(s, f, a.beh) for s, f in sorted(files_by_subject(a.feat).items())]
        with ProcessPoolExecutor(a.workers) as ex:
            tabs = []
            for k, t in enumerate(ex.map(one_person, jobs)):
                if t is not None:
                    tabs.append(t)
                if k % 20 == 0:
                    print(f"{k + 1}/{len(jobs)} people", flush=True)
        d = pd.concat(tabs, ignore_index=True)
        d.to_csv(cache, index=False)
    d["err"] = (d.kind != "correct").astype(int)
    d["theta_"], d["high_"] = d[["p0", "p1", "p2"]].mean(axis=1), d[["p7", "p8", "p9"]].mean(axis=1)
    first = d[(d.kind == "eli") & (d.n_said_before == 0)]
    g = first[first.studied_in_session == 0].copy()
    res = {"sessions": int(d.groupby(["subject", "session"]).ngroups), "people": int(d.subject.nunique()),
           "spoken_words": int(len(d)),
           "labels": {"first_time_errors_any": int(len(first)),
                      "of_which_word_studied_later_in_session": int((first.studied_in_session == 1).sum()),
                      "old_repeat_rate": round(float(first.said_again_later.mean()), 4),
                      "share_of_old_repeats_that_were_studied_later":
                          round(float(first[first.said_again_later == 1].studied_in_session.mean()), 4),
                      "first_time_errors": int(len(g)), "repeated": int(g.said_again_later.sum()),
                      "repeat_rate": round(float(g.said_again_later.mean()), 4),
                      "repeats_in_a_later_list": round(float(g[g.said_again_later == 1].again_later_list.mean()), 4),
                      "repeat_rate_by_list": {f"{lo + 1}-{lo + 4}": round(float(g[(g.list > lo) & (g.list <= lo + 4)]
                                              .said_again_later.mean()), 4) for lo in (0, 4, 8, 12)}}}
    y, base = "said_again_later", "outpos + C(list) + n_lists"
    two = ["theta_", "high_"]
    res["main"] = logit(g, y, f"theta_ + high_ + {base}", two)
    res["checks"] = {
        "without_list_number": logit(g, y, "theta_ + high_ + outpos", two),
        "with_gap_since_previous_word": logit(g.dropna(subset=["gap"]), y, f"theta_ + high_ + np.log(gap + .1) + {base}", two),
        # nothing can return in a later list after the last one, so lists without a single such repeat are dropped
        "repeat_in_a_later_list_only": logit(g[g.groupby("list").again_later_list.transform("sum") > 0], "again_later_list",
                                             f"theta_ + high_ + {base}", two)}
    t = first[first.later_lure == 1].dropna(subset=["lure_old"])
    res["called_old"] = logit(t[t.studied_in_session == 0], "lure_old", "theta_ + high_ + outpos", two)
    bands = {str(int(f)): logit(g, y, f"p{i} + {base}", [f"p{i}"]) for i, f in enumerate(FREQS)}
    bands = {k: {**{q: v[q] for q in ("n", "people")}, **v[f"p{i}"]} for i, (k, v) in enumerate(bands.items())}
    ps = sorted((v["p"], k) for k, v in bands.items())
    run = 0.
    for r, (p, k) in enumerate(ps):                     # Holm correction over the ten bands
        run = max(run, min(1., p * (len(ps) - r)))
        bands[k]["p_holm"] = round(run, 4)
    res["bands"] = bands
    keep = d.groupby("subject").err.transform("sum") >= 10
    dd = d[keep]
    sc = dd.dropna(subset=["score"])
    tm = dd.dropna(subset=["gap"])
    res["separating_errors_from_correct"] = {
        "eeg": mean_ci([auc(x[x.err == 1].score, x[x.err == 0].score) for _, x in sc.groupby("subject")]),
        "output_position_alone": mean_ci([auc(x[x.err == 1].outpos, x[x.err == 0].outpos) for _, x in dd.groupby("subject")]),
        "gap_since_previous_word_alone": mean_ci([auc(x[x.err == 1].gap, x[x.err == 0].gap) for _, x in tm.groupby("subject") if x.err.sum() >= 10])}
    ms = [m for m in (matched_auc(x) for _, x in sc.dropna(subset=["gap"]).groupby("subject")) if m]
    res["separating_errors_from_correct"]["eeg_same_timing_only"] = {**mean_ci([m[0] for m in ms]), "errors": int(sum(m[1] for m in ms))}
    k = d.kind.where(~((d.kind == "eli") & (d.studied_in_session == 1)))
    res["mean_power"] = {n: {q: round(float(v), 5) for q, v in d.groupby(k)[c].mean().items()} for n, c in (("theta", "theta_"), ("high", "high_"))}
    (out / "e2_repeat.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

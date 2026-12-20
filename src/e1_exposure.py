"""Study 3, extra controls: were the spoken errors simply familiar from earlier sessions, and do the intervals hold
when people, not words, are resampled?

PEERS draws the words of every session from one pool, so a new test word may have been studied (or shown as a new test
word) in an earlier session. Part 1 rebuilds that history from the raw behaviour files and compares spoken errors with
unspoken new words of the same session that have exactly the same history. Part 2 repeats the three matched
comparisons of e1_restorage.py and e1_lm_control.py and gives each of them an interval that resamples people.

    python e1_exposure.py --beh DIR --e1 DIR --scores DIR [DIR ...] --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

B = 5000
BAD = {"NAN", "<>", ""}


def one_person(args):
    subject, files = args
    files = sorted(files, key=lambda f: int(re.search(r"_ses-(\d+)", f).group(1)))
    studied_in, lure_in = defaultdict(list), defaultdict(list)
    rows, sess = [], []
    k = 0
    for f in files:
        d = pd.read_csv(f, sep="\t", low_memory=False)
        if "trial_type" not in d:
            continue
        ses = int(re.search(r"_ses-(\d+)", f).group(1))
        w = d.item_name.astype(str).str.upper()
        st = set(w[d.trial_type == "WORD"]) - BAD
        rec = set(w[d.trial_type == "REC_WORD"]) - BAD
        ffr = set(w[d.trial_type == "FFR_REC_WORD"]) - BAD
        lure = d[d.trial_type == "RECOG_LURE"]
        test = d[d.trial_type.isin(["RECOG_LURE", "RECOG_TARGET"])]
        ft = d[d.trial_type == "FFR_REC_WORD"]
        sess.append(dict(subject=subject, session=ses, lists=int(d[d.trial_type == "WORD"].trial.nunique()),
                         words=len(st), has_test=int(len(test) > 0), has_final_recall=int(len(ft) > 0),
                         final_recall_first=float(ft.mstime.max() < test.mstime.min()) if len(ft) and len(test) else np.nan))
        for x, o in zip(lure.item_name.astype(str).str.upper(), lure.recog_resp):
            s, l = studied_in[x], lure_in[x]
            rows.append(dict(subject=subject, session=ses, word=x, old=o, spoken=int(x in rec), in_final_recall=int(x in ffr),
                             n_studied_before=len(s), sessions_since_studied=k - s[-1] if s else np.nan, n_lure_before=len(l)))
        for x in st:
            studied_in[x].append(k)
        for x in set(lure.item_name.astype(str).str.upper()):
            lure_in[x].append(k)
        k += 1
    return rows, sess


def people_ci(subj, v, seed=0):
    """Mean of v with a 95% interval that resamples people (each person brings all their words)."""
    t = pd.DataFrame({"s": np.asarray(subj), "v": np.asarray(v, float)}).groupby("s").v.agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(t), (B, len(t)))
    b = t[i, 0].sum(1) / t[i, 1].sum(1)
    return {"n": int(t[:, 1].sum()), "people": int(len(t)), "diff": round(float(t[:, 0].sum() / t[:, 1].sum()), 4),
            "ci95_people": [round(float(np.percentile(b, q)), 4) for q in (2.5, 97.5)]}


def matched(d, by, cols, scale):
    """Each spoken word against its 3 nearest unspoken words (distance: sum of scaled absolute differences)."""
    s, v = [], []
    for key, g in d.groupby(by):
        sp, ns = g[g.spoken == 1], g[g.spoken == 0]
        if sp.empty or len(ns) < 3:
            continue
        X, o = ns[cols].to_numpy(float) / scale, ns.old.to_numpy(float)
        for r, y in zip(sp[cols].to_numpy(float) / scale, sp.old):
            j = np.argsort(np.abs(X - r).sum(1), kind="stable")[:3]
            s.append(g.subject.iloc[0]); v.append(y - o[j].mean())
    return people_ci(s, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beh", required=True)
    ap.add_argument("--e1", required=True)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    by = defaultdict(list)
    for f in glob.glob(os.path.join(a.beh, "*_task-ltpFR_beh.tsv")):
        by[re.search(r"sub-([A-Za-z0-9]+)_", os.path.basename(f)).group(1)].append(f)
    with ProcessPoolExecutor(6) as ex:
        parts = list(ex.map(one_person, sorted(by.items())))
    d = pd.DataFrame([r for p in parts for r in p[0]]).dropna(subset=["old"])
    s = pd.DataFrame([r for p in parts for r in p[1]])
    d["old"] = d.old.astype(int)
    s = s[s.has_test == 1]
    res = {"sessions": {"n": int(len(s)), "by_number_of_lists": {str(k): int(v) for k, v in s.lists.value_counts().items()},
                        "with_final_free_recall": int(s.has_final_recall.sum()),
                        "final_recall_before_test": float(s.final_recall_first.dropna().mean())}}

    def rate(x):
        return {("spoken" if k else "not_spoken"): {"called_old": round(float(v.old.mean()), 4), "n": int(len(v))}
                for k, v in x.groupby("spoken")}
    g = d.groupby("spoken").n_studied_before
    res["studied_in_an_earlier_session"] = {("spoken" if k else "not_spoken"): round(float((v > 0).mean()), 4) for k, v in g}
    res["all_new_words"] = rate(d)
    res["never_studied_before"] = rate(d[d.n_studied_before == 0])
    res["never_studied_nor_tested_before"] = rate(d[(d.n_studied_before == 0) & (d.n_lure_before == 0)])
    res["first_session_only"] = rate(d[d.session == d.groupby("subject").session.transform("min")])
    res["said_only_in_final_recall"] = rate(d[(d.spoken == 0) & (d.in_final_recall == 1)])
    # same person, same session, same history
    since = np.where(d.n_studied_before == 0, "never", np.where(d.sessions_since_studied == 1, "1",
                     np.where(d.sessions_since_studied <= 3, "2-3", "4+")))
    d["history"] = d.n_studied_before.clip(upper=4).astype(str) + "_" + since + "_" + d.n_lure_before.clip(upper=2).astype(str)
    subj, v = [], []
    for (p, _), x in d.groupby(["subject", "session"]):
        sp = x[x.spoken == 1]
        if len(sp):
            m = x[x.spoken == 0].groupby("history").old.mean()
            for h, o in zip(sp.history, sp.old):
                if h in m.index:
                    subj.append(p); v.append(o - m[h])
    res["matched_same_history"] = people_ci(subj, v)
    # the comparisons of the paper, resampling people
    L = pd.read_csv(os.path.join(a.e1, "e1_lures.csv.gz")).dropna(subset=["old", "sim_max", "sim_top5", "log_rank"])
    L["old"] = L.old.astype(int)
    res["called_old_gap"] = {}
    t = L.groupby(["subject", "spoken"]).old.agg(["sum", "size"]).unstack(fill_value=0).to_numpy(float)   # sum0,sum1,n0,n1
    rng = np.random.default_rng(0)
    i = rng.integers(0, len(t), (B, len(t)))
    q = t[i].sum(1)
    for nm, c in (("not_spoken", 0), ("spoken", 1)):
        res["called_old_gap"][nm] = {"mean": round(float(t[:, c].sum() / t[:, c + 2].sum()), 4),
                                     "ci95_people": [round(float(np.percentile(q[:, c] / q[:, c + 2], z)), 4) for z in (2.5, 97.5)]}
    res["matched_related"] = matched(L, ["subject", "session"], ["sim_max", "sim_top5"], np.ones(2))
    files = [f for r in a.scores for f in glob.glob(os.path.join(r, "**", "word_scores_*.csv.gz"), recursive=True)]
    ws = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    ws = ws[ws.kind == "lure"].drop_duplicates(["subject", "session", "word"]).rename(columns={"word": "w"})
    M = L.assign(w=L.word.str.lower()).merge(ws[["subject", "session", "w", "pmi", "lp_none"]], on=["subject", "session", "w"]).dropna(subset=["pmi"])
    res["matched_predictable"] = matched(M, "subject", ["pmi", "lp_none"], M[["pmi", "lp_none"]].std().to_numpy())
    # same word, said by some people and not by others: resample people on both sides
    words = L[L.word.isin(L[L.spoken == 1].word)]
    tot = words.groupby(["word", "subject", "spoken"]).old.agg(["sum", "size"]).reset_index()
    people = {p: i for i, p in enumerate(sorted(L.subject.unique()))}
    wid = {w: i for i, w in enumerate(sorted(tot.word.unique()))}
    A = np.zeros((2, 2, len(wid), len(people)))
    for r in tot.itertuples():
        A[int(r.spoken), 0, wid[r.word], people[r.subject]] = r.sum
        A[int(r.spoken), 1, wid[r.word], people[r.subject]] = r.size

    def within(weight):
        s1, n1, s0, n0 = (A[i, j] @ weight for i, j in ((1, 0), (1, 1), (0, 0), (0, 1)))
        ok = (n1 > 0) & (n0 > 0)
        return float((s1[ok] / n1[ok] - s0[ok] / n0[ok]).mean()), int(ok.sum())
    pt, nw = within(np.ones(len(people)))
    bs = [within(np.bincount(rng.integers(0, len(people), len(people)), minlength=len(people)).astype(float))[0] for _ in range(2000)]
    res["matched_same_word"] = {"words": nw, "diff": round(pt, 4), "ci95_people": [round(float(np.percentile(bs, z)), 4) for z in (2.5, 97.5)]}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "e1_exposure.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

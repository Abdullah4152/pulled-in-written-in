"""E1: do people re-store their own recall errors? (PEERS ltpFR, OpenNeuro ds004395, behaviour only)

In each ltpFR session a participant studies 16 lists of 16 words, recalls each list aloud, and at the end of the
session takes a recognition test (160 studied words, 160 never-studied words, old/new and confidence 1-5).
A word spoken during a list recall that was never studied in the session is an extra-list intrusion (ELI);
a studied word spoken during the recall of a later list is a prior-list intrusion (PLI).

Question (the human counterpart of "every recall is a write"): when a never-studied word was produced as an
intrusion earlier in the session and later appears as a recognition lure, is it falsely called "old" more often,
and with more confidence, than other lures, after allowing for how strongly it is related to the studied words?

Controls: semantic similarity of the lure to the session's studied words (GloVe 300d, maximum and mean of the five
closest); word frequency (rank in the GloVe vocabulary); participant fixed effects; and a within-word comparison
(the same word as a lure in sessions where it was not spoken).

    python e1_restorage.py --beh DIR --out DIR [--glove PATH_OR_HF]

Outputs: e1_lures.csv.gz, e1_targets.csv.gz, e1_summary.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def session_tables(path: str):
    d = pd.read_csv(path, sep="\t", low_memory=False)
    if "trial_type" not in d or not (d.trial_type == "RECOG_LURE").any():
        return None, None
    m = re.search(r"sub-([A-Za-z0-9]+)_ses-(\d+)", os.path.basename(path))
    subj, ses = m.group(1), int(m.group(2))
    w = d[d.trial_type == "WORD"]
    lists = {int(t): [str(x).upper() for x in g.item_name] for t, g in w.groupby("trial")}
    studied_at = {}
    for L in sorted(lists):
        for x in lists[L]:
            studied_at.setdefault(x, L)
    rec = d[d.trial_type == "REC_WORD"].sort_values("mstime")
    eli_count, eli_lists, pli_count, recalled_own = defaultdict(int), defaultdict(set), defaultdict(int), set()
    n_rec = n_eli = n_pli = 0
    for _, r in rec.iterrows():
        x, L = str(r.item_name).upper(), int(r.trial)
        if not x or x in ("NAN", "<>"):
            continue
        n_rec += 1
        if x in lists.get(L, []):
            recalled_own.add(x)
        elif x in studied_at and studied_at[x] < L:
            pli_count[x] += 1
            n_pli += 1
        elif x not in studied_at or studied_at[x] > L:
            eli_count[x] += 1
            eli_lists[x].add(L)
            n_eli += 1
    studied_words = list(studied_at)
    rows_l, rows_t = [], []
    for _, r in d[d.trial_type.isin(["RECOG_LURE", "RECOG_TARGET"])].iterrows():
        x = str(r.item_name).upper()
        base = {"subject": subj, "session": ses, "word": x, "old": r.recog_resp, "conf": r.recog_conf}
        if r.trial_type == "RECOG_LURE":
            rows_l.append({**base, "spoken": int(eli_count.get(x, 0) > 0), "n_spoken": eli_count.get(x, 0),
                           "first_list_spoken": min(eli_lists[x]) if x in eli_lists else np.nan})
        else:
            rows_t.append({**base, "list": studied_at.get(x), "recalled": int(x in recalled_own),
                           "pli": int(pli_count.get(x, 0) > 0), "n_pli": pli_count.get(x, 0)})
    meta = {"subject": subj, "session": ses, "n_rec": n_rec, "n_eli": n_eli, "n_pli": n_pli, "studied": studied_words}
    return (pd.DataFrame(rows_l), pd.DataFrame(rows_t)), meta


def load_glove(src: str):
    """Word vectors as {word: unit vector} plus a frequency rank. src: a glove .txt file, or 'hf' for the
    sentence-transformers copy of GloVe 6B 300d on the Hugging Face hub."""
    if src == "hf":
        from huggingface_hub import hf_hub_download
        import torch
        repo = "sentence-transformers/average_word_embeddings_glove.6B.300d"
        vocab_p = hf_hub_download(repo, "0_WordEmbeddings/whitespacetokenizer_config.json")
        w_p = hf_hub_download(repo, "0_WordEmbeddings/pytorch_model.bin")
        vocab = json.load(open(vocab_p))["vocab"]
        W = torch.load(w_p, map_location="cpu")
        W = next(v for v in W.values()).numpy().astype(np.float32)
    else:
        vocab, vecs = [], []
        with open(src, encoding="utf-8") as f:
            for line in f:
                p = line.rstrip().split(" ")
                vocab.append(p[0])
                vecs.append(np.asarray(p[1:], dtype=np.float32))
        W = np.vstack(vecs)
    W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)
    index = {w: i for i, w in enumerate(vocab)}
    return W, index


def similarity_features(lures: pd.DataFrame, metas: dict, W, index):
    """For each lure: max and top-5 mean cosine to the session's studied words; log frequency rank."""
    smax, stop5, frank = [], [], []
    cache = {}
    for (s, ses), g in lures.groupby(["subject", "session"]):
        key = (s, ses)
        if key not in cache:
            ids = [index[w.lower()] for w in metas[key]["studied"] if w.lower() in index]
            cache = {key: W[ids]}
        S = cache[key]
        for w in g.word:
            i = index.get(w.lower())
            if i is None or len(S) == 0:
                smax.append(np.nan); stop5.append(np.nan); frank.append(np.nan)
                continue
            c = S @ W[i]
            c.sort()
            smax.append(float(c[-1])); stop5.append(float(c[-5:].mean())); frank.append(float(np.log1p(i)))
    lures = lures.copy()
    order = [idx for _, g in lures.groupby(["subject", "session"]) for idx in g.index]
    lures.loc[order, "sim_max"] = smax
    lures.loc[order, "sim_top5"] = stop5
    lures.loc[order, "log_rank"] = frank
    return lures


def fit(lures: pd.DataFrame):
    import statsmodels.formula.api as smf
    out = {}
    d = lures.dropna(subset=["old", "sim_max", "sim_top5", "log_rank"]).copy()
    d["old"] = d["old"].astype(int)
    # signed oldness: "old" with confidence c -> +c, "new" with confidence c -> -c (range -5..5)
    d["oldness"] = np.where(d.old == 1, d.conf, -d.conf)
    out["n_lures"] = int(len(d))
    out["n_spoken_lures"] = int(d.spoken.sum())
    out["n_subjects"] = int(d.subject.nunique())
    out["fa_spoken"] = float(d[d.spoken == 1].old.mean()) if d.spoken.any() else None
    out["fa_not_spoken"] = float(d[d.spoken == 0].old.mean())
    out["conf_spoken"] = float(d[d.spoken == 1].conf.mean()) if d.spoken.any() else None
    out["conf_not_spoken"] = float(d[d.spoken == 0].conf.mean())
    out["sure_old_spoken"] = float(((d.old == 1) & (d.conf >= 5))[d.spoken == 1].mean()) if d.spoken.any() else None
    out["sure_old_not_spoken"] = float(((d.old == 1) & (d.conf >= 5))[d.spoken == 0].mean())
    out["oldness_spoken"] = float(d[d.spoken == 1].oldness.mean()) if d.spoken.any() else None
    out["oldness_not_spoken"] = float(d[d.spoken == 0].oldness.mean())
    # logistic regression with participant fixed effects; standard errors clustered by participant
    m = smf.logit("old ~ spoken + sim_max + sim_top5 + log_rank + C(subject)", data=d).fit(
        disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": d.subject.astype("category").cat.codes})
    for k in ["spoken", "sim_max", "sim_top5", "log_rank"]:
        out[f"logit_{k}"] = {"coef": float(m.params[k]), "se": float(m.bse[k]), "p": float(m.pvalues[k])}
    # confidence (1-5, higher = more sure it is old for "old" answers? coded as given) as a linear outcome
    mc = smf.ols("conf ~ spoken + sim_max + sim_top5 + log_rank + C(subject)", data=d.dropna(subset=["conf"])).fit(
        cov_type="cluster", cov_kwds={"groups": d.dropna(subset=["conf"]).subject.astype("category").cat.codes})
    out["ols_conf_spoken"] = {"coef": float(mc.params["spoken"]), "se": float(mc.bse["spoken"]),
                              "p": float(mc.pvalues["spoken"])}
    mo = smf.ols("oldness ~ spoken + sim_max + sim_top5 + log_rank + C(subject)", data=d.dropna(subset=["oldness"])).fit(
        cov_type="cluster", cov_kwds={"groups": d.dropna(subset=["oldness"]).subject.astype("category").cat.codes})
    out["ols_oldness_spoken"] = {"coef": float(mo.params["spoken"]), "se": float(mo.bse["spoken"]),
                                 "p": float(mo.pvalues["spoken"])}
    # matched: each spoken lure against the unspoken lures of the same session closest to it in relatedness
    diffs = []
    for (s, ses), g in d.groupby(["subject", "session"]):
        sp, ns = g[g.spoken == 1], g[g.spoken == 0]
        for _, r in sp.iterrows():
            dist = (ns.sim_max - r.sim_max).abs() + (ns.sim_top5 - r.sim_top5).abs()
            near = ns.loc[dist.nsmallest(3).index]
            if len(near):
                diffs.append((r.old - near.old.mean(), r.oldness - near.oldness.dropna().mean() if near.oldness.notna().any() else np.nan,
                              float((near.sim_max - r.sim_max).mean())))
    if diffs:
        a = np.array(diffs)
        rng = np.random.default_rng(1)
        bo = [a[rng.integers(0, len(a), len(a)), 0].mean() for _ in range(5000)]
        ok = np.isfinite(a[:, 1])                  # items without a confidence rating have no oldness
        bo2 = [np.nanmean(a[rng.integers(0, len(a), len(a)), 1]) for _ in range(5000)]
        out["matched_3nn"] = {"n": len(a), "fa_diff": float(a[:, 0].mean()),
                              "oldness_diff": float(np.nanmean(a[:, 1])), "n_oldness": int(ok.sum()),
                              "ci95_oldness_diff": [float(np.nanpercentile(bo2, 2.5)), float(np.nanpercentile(bo2, 97.5))],
                              "ci95_fa_diff": [float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))],
                              "mean_sim_gap": float(a[:, 2].mean())}
    # within-word: the same word as a lure when spoken earlier versus when not spoken (any participant)
    words = d[d.spoken == 1].word.unique()
    pairs = []
    for w in words:
        g = d[d.word == w]
        a, b = g[g.spoken == 1].old.mean(), g[g.spoken == 0].old.mean()
        if g.spoken.sum() and (g.spoken == 0).sum():
            pairs.append((a, b, int(g.spoken.sum()), int((g.spoken == 0).sum())))
    if pairs:
        diff = np.array([a - b for a, b, _, _ in pairs])
        rng = np.random.default_rng(0)
        boots = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
        out["within_word"] = {"n_words": len(pairs), "mean_diff": float(diff.mean()),
                              "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--glove", default="hf")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.beh, "*_task-ltpFR_beh.tsv")))[: a.limit]
    L, T, metas = [], [], {}
    for i, f in enumerate(files):
        try:
            tabs, meta = session_tables(f)
        except Exception as e:  # noqa: BLE001
            print("skip", os.path.basename(f), type(e).__name__, e)
            continue
        if tabs is None:
            continue
        L.append(tabs[0]); T.append(tabs[1])
        metas[(meta["subject"], meta["session"])] = meta
        if i % 500 == 0:
            print(f"{i}/{len(files)} sessions read", flush=True)
    lures, targets = pd.concat(L, ignore_index=True), pd.concat(T, ignore_index=True)
    sess = pd.DataFrame([{k: v for k, v in m.items() if k != "studied"} for m in metas.values()])
    print(f"{len(sess)} sessions with recognition, {sess.subject.nunique()} participants; "
          f"intrusions per session: ELI {sess.n_eli.mean():.2f}, PLI {sess.n_pli.mean():.2f}", flush=True)
    W, index = load_glove(a.glove)
    lures = similarity_features(lures, metas, W, index)
    lures.to_csv(out / "e1_lures.csv.gz", index=False)
    targets.to_csv(out / "e1_targets.csv.gz", index=False)
    sess.to_csv(out / "e1_sessions.csv", index=False)
    summ = {"sessions": int(len(sess)), "participants": int(sess.subject.nunique()),
            "eli_per_session": float(sess.n_eli.mean()), "pli_per_session": float(sess.n_pli.mean())}
    summ.update(fit(lures))
    t = targets.dropna(subset=["old"])
    summ["targets"] = {
        "hit_recalled_only": float(t[(t.recalled == 1) & (t.pli == 0)].old.mean()),
        "hit_recalled_and_pli": float(t[(t.recalled == 1) & (t.pli == 1)].old.mean()),
        "hit_pli_not_recalled": float(t[(t.recalled == 0) & (t.pli == 1)].old.mean()),
        "hit_never_recalled": float(t[(t.recalled == 0) & (t.pli == 0)].old.mean()),
        "conf_recalled_only": float(t[(t.recalled == 1) & (t.pli == 0)].conf.mean()),
        "conf_recalled_and_pli": float(t[(t.recalled == 1) & (t.pli == 1)].conf.mean()),
        "n_pli_targets": int(t.pli.sum())}
    (out / "e1_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

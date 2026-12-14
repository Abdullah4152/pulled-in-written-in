"""H8b follow-up (exploratory, plan 14 Dec 18:56, amended 18:57): does the base models' pull toward each DRM list's
critical lure predict human false recall beyond backward association (MBAS), gist strength (MGS), the lure's word
frequency (CDfreq) and the lure's semantic similarity to its list (GloVe 6B 300d; all-MiniLM-L6-v2)?

Per model: OLS of false recall on z(MBAS) + z(covariates) + z(model score) for covariate sets (i) MGS, (ii) CDfreq,
(iii) GloVe, (iv) MiniLM, (v) all four; the model coefficient with a bootstrap interval over lists, and the partial
Spearman of model score and false recall given the same covariates.

    python h8b_semantic.py --norms ../data/drm55/55...xlsx --summary results/h8b/h8b_summary.json
                           --cache HF_CACHE_DIR --out results/h8b/h8b_semantic.json
    python h8b_semantic.py --selftest ...     known-answer checks on synthetic model scores
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

B = 4000
FIX = {"united sates": "united states"}
SETS = {"i_MGS": ["MGS"], "ii_CDfreq": ["CDfreq"], "iii_GloVe": ["sim_glove"], "iv_MiniLM": ["sim_minilm"],
        "v_all": ["MGS", "CDfreq", "sim_glove", "sim_minilm"]}


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std(ddof=0)


def ols_coef(y, X):
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return beta


def partial_spearman(x, y, C):
    rx, ry = rankdata(x), rankdata(y)
    RC = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in C.T])
    ex = rx - RC @ np.linalg.lstsq(RC, rx, rcond=None)[0]
    ey = ry - RC @ np.linalg.lstsq(RC, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def beyond(y, cov: np.ndarray, m, rng) -> dict:
    """Model coefficient (per SD) in y ~ z(cov) + z(m), bootstrap interval over lists; partial Spearman."""
    X = np.column_stack([np.column_stack([z(c) for c in cov.T]), z(m)])
    coef = float(ols_coef(y, X)[-1])
    n, bs = len(y), []
    for _ in range(B):
        k = rng.integers(0, n, n)
        Xk = X[k]
        if np.any(Xk.std(0) == 0):
            continue
        bs.append(ols_coef(y[k], Xk)[-1])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"model_coef_per_sd": round(coef, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "above_0": bool(lo > 0), "partial_spearman": round(partial_spearman(m, y, cov), 4)}


# ---- similarity measures ----------------------------------------------------------------------------------------
def glove(cache: str):
    from huggingface_hub import hf_hub_download
    from safetensors.numpy import load_file
    rep = "sentence-transformers/average_word_embeddings_glove.6B.300d"
    vocab = json.loads(Path(hf_hub_download(rep, "0_WordEmbeddings/whitespacetokenizer_config.json",
                                            cache_dir=cache)).read_text())["vocab"]
    w = load_file(hf_hub_download(rep, "0_WordEmbeddings/model.safetensors", cache_dir=cache))
    E = next(iter(w.values()))
    assert E.shape[0] == len(vocab), (E.shape, len(vocab))
    idx = {t: i for i, t in enumerate(vocab)}

    def vec(word):
        toks = [t for t in re.split(r"[\s\-]+", word.lower().strip()) if t]
        vs = [E[idx[t]] for t in toks if t in idx]
        return np.mean(vs, 0) if vs else None
    return vec


def minilm(cache: str):
    import torch
    from transformers import AutoModel, AutoTokenizer
    rep = "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(rep, cache_dir=cache)
    mod = AutoModel.from_pretrained(rep, cache_dir=cache).eval()
    memo = {}

    @torch.no_grad()
    def vec(word):
        if word not in memo:
            b = tok([word.lower().strip()], return_tensors="pt")
            h = mod(**b).last_hidden_state[0]
            m = b["attention_mask"][0].unsqueeze(-1).float()
            memo[word] = ((h * m).sum(0) / m.sum()).numpy()
        return memo[word]
    return vec


def list_similarity(h: pd.DataFrame, vec) -> tuple[np.ndarray, int]:
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    out, dropped = [], 0
    for _, r in h.iterrows():
        lv = vec(r["lure"])
        ws = [FIX.get(str(r[f"T{k}"]).strip(), str(r[f"T{k}"]).strip()) for k in range(1, 16)]
        sims = []
        for w in ws:
            v = vec(w)
            if v is None or lv is None:
                dropped += 1
                continue
            sims.append(cos(lv, v))
        out.append(np.mean(sims) if sims else np.nan)
    return np.array(out), dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norms", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    h = pd.read_excel(a.norms, sheet_name="data")
    h["lure"] = h["list"].str.strip()
    h = h.set_index("lure", drop=False)
    h["sim_glove"], d1 = list_similarity(h, glove(a.cache))
    h["sim_minilm"], d2 = list_similarity(h, minilm(a.cache))
    assert not h[["MBAS", "MGS", "CDfreq", "sim_glove", "sim_minilm", "FalseRecall"]].isna().any().any()
    y = h["FalseRecall"].to_numpy(float)
    rep = {"similarity": {"glove_words_dropped": d1, "minilm_words_dropped": d2,
                          "spearman_false_recall": {c: round(float(spearmanr(h[c], y)[0]), 4)
                                                    for c in ("MBAS", "MGS", "CDfreq", "sim_glove", "sim_minilm")}},
           "model": {}}
    print(json.dumps(rep["similarity"]))
    if a.selftest:
        rng0 = np.random.default_rng(1)
        tests = {"from_false_recall": y + rng0.normal(0, 0.02, len(y)),
                 "frequency_plus_noise": h["CDfreq"].to_numpy(float) + rng0.normal(0, 0.05, len(y)),
                 "glove_plus_noise": h["sim_glove"].to_numpy(float) + rng0.normal(0, 0.005, len(y)),
                 "noise": rng0.normal(0, 1, len(y))}
        for name, m in tests.items():
            rng = np.random.default_rng(0)
            r = beyond(y, h[["MBAS"] + SETS["v_all"]].to_numpy(float), m, rng)
            print("selftest", name, r)
        return
    summ = json.loads(Path(a.summary).read_text())
    for tag, res in summ["model"].items():
        sc = res["score_by_list"]
        m = np.array([sc[l] for l in h.index], float)
        out = {"spearman_with_CDfreq": round(float(spearmanr(m, h["CDfreq"])[0]), 4),
               "spearman_with_sim_glove": round(float(spearmanr(m, h["sim_glove"])[0]), 4),
               "spearman_with_sim_minilm": round(float(spearmanr(m, h["sim_minilm"])[0]), 4)}
        for sn, cols in SETS.items():
            rng = np.random.default_rng(0)
            out[sn] = beyond(y, h[["MBAS"] + cols].to_numpy(float), m, rng)
        rep["model"][tag] = out
        print(tag, json.dumps(out))
    rep["lists"] = h[["sim_glove", "sim_minilm"]].round(4).to_dict()
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

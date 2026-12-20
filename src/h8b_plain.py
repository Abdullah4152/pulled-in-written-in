"""Study 1, robustness: lure pull read from plain text ("List K-482: w1, ..., w15,") instead of the chat format, for nine
base models and their nine instruction-tuned versions. Exploratory, run after the chat-format results were known.

Same tests as h8b_norms.py and h8b_heldout.py (Spearman with people, gain beyond backward association, left-out lists,
permutation test with Holm correction over the 18 models), and three comparisons over lists (bootstrap): base against tuned,
plain text against chat for the tuned models, and the size of a model against its correlation (descriptive).

    python h8b_plain.py --norms ../data/drm55/55...xlsx --pull DIR --chat results/h8b/h8b_summary.json --lists drm55_lists.json --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from h8b_heldout import holm, loo, perm_p, q2
from h8b_norms import analyse, ci

PAIRS = [(1, "gemma-3-1b-pt", "gemma-3-1b-it", "gemma-3-1b-it"), (1.7, "qwen3-1.7b-base", "qwen3-1.7b", "qwen3-1.7b"),
         (4, "gemma-3-4b-pt", "gemma-3-4b-it", "gemma-3-4b-it"), (7, "olmo-3-1025-7b", "olmo-3-7b-instruct", "olmo-3-7b-it"),
         (8, "qwen3-8b-base", "qwen3-8b", "qwen3-8b"), (8, "llama-3.1-8b", "llama-3.1-8b-instruct", "llama-3.1-8b-it"),
         (12, "gemma-3-12b-pt", "gemma-3-12b-it", "gemma-3-12b-it"), (14, "qwen3-14b-base", "qwen3-14b", "qwen3-14b"),
         (27, "gemma-3-27b-pt", "gemma-3-27b-it", "gemma-3-27b-it")]


def main():
    ap = argparse.ArgumentParser()
    for k in ("--norms", "--pull", "--chat", "--lists", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    h = pd.read_excel(a.norms, sheet_name="data")
    h["lure"] = h["list"].str.strip()
    h = h.set_index("lure")
    lures = list(json.loads(Path(a.lists).read_text(encoding="utf-8")))
    assert sorted(lures) == sorted(h.index)
    h = h.loc[lures]
    y, z = h.FalseRecall.to_numpy(float), lambda v: (v - v.mean()) / v.std(ddof=0)
    bas = z(h.MBAS.to_numpy(float))[:, None]
    chat = json.loads(Path(a.chat).read_text())["model"]
    score, res, p = {}, {}, {}
    for size, base, tuned, _ in PAIRS:
        for tag, kind in ((base, "base"), (tuned, "tuned")):
            d = json.loads((Path(a.pull) / tag / "drm55_lists.json").read_text())
            D = np.array([d[k]["lure_adv"] for k in sorted(d, key=int)])
            assert D.shape == (30, 55), (tag, D.shape)
            m = score[tag] = D.mean(0)
            r = analyse(m, h, np.random.default_rng(0))
            p[tag] = perm_p(y, bas, z(m), np.random.default_rng(0))
            res[tag] = {"size_b": size, "kind": kind, **r, "split_half": round(float(spearmanr(D[:15].mean(0), D[15:].mean(0))[0]), 4),
                        "q2_bas": round(q2(y, loo(y, bas)), 4), "q2_bas_pull": round(q2(y, loo(y, np.column_stack([bas, z(m)]))), 4), "p_beyond_bas": round(p[tag], 5)}
    for k, v in holm(p).items():
        res[k]["p_beyond_bas_holm"] = round(v, 5)
    idx = [np.random.default_rng(1).integers(0, 55, (4000, 55))][0]
    rho = lambda m, i=slice(None): spearmanr(m[i], y[i])[0]
    ch = {t: np.array([chat[f"{c} (results)"]["score_by_list"][x] for x in lures]) for _, _, t, c in PAIRS}

    def compare(A, B):
        per = [rho(x) - rho(w) for x, w in zip(A, B)]
        bs = [np.mean([rho(x, i) - rho(w, i) for x, w in zip(A, B)]) for i in idx]
        return {"mean_difference": round(float(np.mean(per)), 4), "ci95": ci(bs), "per_pair": [round(float(x), 4) for x in per]}

    def mean_rho(A):
        return {"mean": round(float(np.mean([rho(x) for x in A])), 4), "ci95": ci([np.mean([rho(x, i) for x in A]) for i in idx])}
    B, T = [score[b] for _, b, _, _ in PAIRS], [score[t] for _, _, t, _ in PAIRS]
    C = [ch[t] for _, _, t, _ in PAIRS]
    sizes = [s for s, *_ in PAIRS]
    out = {"model": res, "mean_spearman": {"base_plain": mean_rho(B), "tuned_plain": mean_rho(T), "tuned_chat": mean_rho(C)},
           "tuned_minus_base_plain": compare(T, B), "chat_minus_plain_tuned": compare(C, T),
           "agreement_of_list_scores": {"base_vs_tuned_plain": [round(float(spearmanr(x, w)[0]), 3) for x, w in zip(B, T)],
                                        "chat_vs_plain_tuned": [round(float(spearmanr(x, w)[0]), 3) for x, w in zip(C, T)]},
           "size_vs_spearman": {n: round(float(spearmanr(sizes, [rho(x) for x in A])[0]), 3) for n, A in (("base_plain", B), ("tuned_plain", T), ("tuned_chat", C))},
           "order": [list(x) for x in PAIRS]}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "h8b_plain.json").write_text(json.dumps(out, indent=1))
    for t, r in res.items():
        s2 = r["S2_beyond_MBAS"]
        print(f"{t:22s} recall {r['P_false_recall']['spearman']:.2f} {r['P_false_recall']['ci95']} recog {r['S1_false_recognition']['spearman']:.2f} {r['S1_false_recognition']['ci95']} "
              f"points {100 * s2['model_coef_per_sd']:.1f} {s2['coef_ci95']} q2 {r['q2_bas_pull']:.3f} p {r['p_beyond_bas']} holm {r['p_beyond_bas_holm']}")
    print(json.dumps({k: v for k, v in out.items() if k not in ("model", "order")}, indent=1))


if __name__ == "__main__":
    main()

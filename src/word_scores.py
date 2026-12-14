"""E1/E3 link: how strongly does a language model expect each recognition word, given the session's studied words?

For every ltpFR session with a recognition test (e1_studied.csv.gz from analysis/peers_studied.py: all studied
words in study order; e1_targets.csv.gz and e1_lures.csv.gz: the recognition items), a base language model reads

    The following words were studied in a memory experiment: w1, w2, ..., wn.
    Another word that was studied:

and scores each recognition word w as the continuation " w" plus a line break (the break marks the word's end, so
a word is not rewarded for being the start of a longer one). The same continuation after the prompt with no words
gives the word's own baseline; the difference (pointwise mutual information) is how much the studied list raises
the word, with frequency removed. The list prefix is run once per session and its cache reused for every candidate.

Output: word_scores.csv.gz with subject, session, word, kind (lure/target), lp_list, lp_none, pmi.

    python word_scores.py --e1 DIR_WITH_E1_TABLES --studied e1_studied.csv.gz --model Qwen/Qwen3-4B-Base --out DIR
                          [--sessions N] [--dtype fp32] [--part k/n]
Memory: the prefix cache is repeated once per candidate in a chunk; at 4B, fp32 and 600 prefix tokens that is
about 180 MB per candidate, so keep --chunk at 16 on a 16 GB card.
"""
from __future__ import annotations

import argparse
import copy
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HEAD = "The following words were studied in a memory experiment: "
TAIL = "\nAnother word that was studied:"


@torch.inference_mode()
def continuation_logp(model, tok, prefix: str, words: list[str], chunk: int, device) -> np.ndarray:
    pre = tok(prefix, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
    out = model(input_ids=pre, use_cache=True)
    cache, last = out.past_key_values, torch.log_softmax(out.logits[0, -1].float(), -1)
    P = pre.shape[1]
    res = np.zeros(len(words))
    for b in range(0, len(words), chunk):
        part = words[b: b + chunk]
        suf = [tok(" " + w.lower() + "\n", add_special_tokens=False).input_ids for w in part]
        L = max(len(s) for s in suf)
        ids = torch.full((len(part), L), tok.pad_token_id or 0, dtype=torch.long)
        mask = torch.zeros((len(part), L), dtype=torch.long)
        for r, s in enumerate(suf):
            ids[r, :len(s)] = torch.tensor(s)
            mask[r, :len(s)] = 1
        ids, mask = ids.to(device), mask.to(device)
        c = copy.deepcopy(cache)
        c.batch_repeat_interleave(len(part))
        attn = torch.cat([torch.ones((len(part), P), dtype=torch.long, device=device), mask], 1)
        o = model(input_ids=ids, attention_mask=attn, past_key_values=c, use_cache=True)
        lp = torch.log_softmax(o.logits.float(), -1)                        # [B, L, V]
        first = last[ids[:, 0]]                                             # first suffix token, from the prefix
        rest = lp[:, :-1].gather(2, ids[:, 1:, None])[..., 0] * mask[:, 1:]
        res[b: b + len(part)] = (first + rest.sum(1)).cpu().numpy()
        del c, o, lp
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", required=True)
    ap.add_argument("--studied", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sessions", type=int, default=0, help="only the first N sessions (testing)")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--part", default="0/1", help="k/n: this job's share of the sessions")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[a.dtype]
    tok = AutoTokenizer.from_pretrained(a.model)
    kw = {"device_map": "auto"} if torch.cuda.device_count() > 1 else {}
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dt, **kw)
    if not kw:
        model = model.to(dev)
    model.eval()
    device = next(model.parameters()).device
    tg = pd.read_csv(os.path.join(a.e1, "e1_targets.csv.gz"))
    lu = pd.read_csv(os.path.join(a.e1, "e1_lures.csv.gz"))
    sd = pd.read_csv(a.studied).sort_values(["subject", "session", "pos"], kind="stable")
    keys = sorted(set(map(tuple, tg[["subject", "session"]].drop_duplicates().to_numpy())) &
                  set(map(tuple, sd[["subject", "session"]].drop_duplicates().to_numpy())))
    k, n = map(int, a.part.split("/"))
    keys = keys[k::n]
    if a.sessions:
        keys = keys[: a.sessions]
    # baseline: each word after the prompt with no studied words (once per word)
    vocab = sorted(set(tg.word.str.lower()) | set(lu.word.str.lower()))
    base = dict(zip(vocab, continuation_logp(model, tok, HEAD.rstrip() + TAIL, vocab, a.chunk, device)))
    rows, t0 = [], time.time()
    tg_g, lu_g, sd_g = tg.groupby(["subject", "session"]), lu.groupby(["subject", "session"]), sd.groupby(["subject", "session"])
    for j, key in enumerate(keys):
        studied = [w.lower() for w in sd_g.get_group(key).word]
        cands = [(w.lower(), "target") for w in tg_g.get_group(key).word] + \
                ([(w.lower(), "lure") for w in lu_g.get_group(key).word] if key in lu_g.groups else [])
        lp = continuation_logp(model, tok, HEAD + ", ".join(studied) + "." + TAIL, [w for w, _ in cands], a.chunk, device)
        for (w, kind), x in zip(cands, lp):
            rows.append((key[0], key[1], w, kind, float(x), float(base[w])))
        if j % 50 == 0:
            print(f"{j + 1}/{len(keys)} sessions, {time.time() - t0:.0f}s", flush=True)
    d = pd.DataFrame(rows, columns=["subject", "session", "word", "kind", "lp_list", "lp_none"])
    d["pmi"] = d.lp_list - d.lp_none
    Path(a.out).mkdir(parents=True, exist_ok=True)
    d.to_csv(Path(a.out) / f"word_scores_{k}of{n}.csv.gz", index=False)
    print(f"done: {len(d)} words from {len(keys)} sessions in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

"""A model read as plain text (no chat format): log-probability of words after a prefix. Works for base models."""
from __future__ import annotations

import copy

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class PlainLM:
    clean = True                                                # for emw.run.Models

    def __init__(self, model_id: str, device: str, devices=None, max_memory: str = "36GiB"):
        self.tok = AutoTokenizer.from_pretrained(model_id)
        gpu = str(device).startswith("cuda")
        kw = {"device_map": "auto", "max_memory": {int(i): max_memory for i in devices}} if devices else \
            ({"device_map": {"": device}} if gpu else {})
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16 if gpu else torch.float32,
                                                          low_cpu_mem_usage=True, **kw).eval()
        emb = self.model.get_input_embeddings().weight
        self.device, self.vocab, self.budget = emb.device, emb.shape[0], 3e9
        if gpu:                                                 # half of what is free once the model is loaded, on the fullest GPU
            self.budget = 0.5 * min(torch.cuda.mem_get_info(int(i))[0] for i in (devices or [torch.device(device).index]))
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)
        self.how = None

    def ids(self, prefix: str, word: str, end: str):
        pre = self.tok(prefix, add_special_tokens=True).input_ids
        return pre, self.tok(" " + word.lower() + end, add_special_tokens=False).input_ids

    @torch.inference_mode()
    def direct(self, prefix: str, words: list[str], end: str) -> np.ndarray:
        """Prefix and word run together, without a cache."""
        it = [self.ids(prefix, w, end) for w in words]
        L, keep = max(len(a) + len(b) for a, b in it), max(len(b) for _, b in it) + 1
        bs, out = max(1, int(self.budget / (self.vocab * 10 * keep + L * 6e5))), []
        for s in range(0, len(it), bs):
            part = it[s: s + bs]
            ids = torch.full((len(part), L), self.pad, dtype=torch.long)
            mask = torch.zeros((len(part), L), dtype=torch.long)
            for r, (a, b) in enumerate(part):                    # left padding: every word ends at the last position
                n = len(a) + len(b)
                ids[r, L - n:], mask[r, L - n:] = torch.tensor(a + b), 1
            lp = torch.log_softmax(self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                                              logits_to_keep=keep).logits.float(), -1)
            for r, (_, b) in enumerate(part):
                t = torch.tensor(b, device=lp.device)
                out.append(float(lp[r, keep - len(b) - 1: keep - 1].gather(1, t[:, None]).sum()))
        return np.array(out)

    @torch.inference_mode()
    def cached(self, prefix: str, words: list[str], end: str) -> np.ndarray:
        """The prefix is run once and its cache is shared by all words."""
        pre, suf = self.ids(prefix, "x", end)[0], [self.ids(prefix, w, end)[1] for w in words]
        o = self.model(input_ids=torch.tensor([pre], device=self.device), use_cache=True, logits_to_keep=1)
        last, cache, P = torch.log_softmax(o.logits[0, -1].float(), -1), o.past_key_values, len(pre)
        out, L = np.zeros(len(words)), max(map(len, suf))
        bs = max(1, int(self.budget / (self.vocab * 10 * L + P * 6e5)))      # logits, and at most 0.6 MB of cache per token
        for s in range(0, len(words), bs):
            part = suf[s: s + bs]
            ids = torch.full((len(part), L), self.pad, dtype=torch.long)
            mask = torch.zeros((len(part), L), dtype=torch.long)
            for r, b in enumerate(part):
                ids[r, :len(b)], mask[r, :len(b)] = torch.tensor(b), 1
            c = copy.deepcopy(cache)
            c.batch_repeat_interleave(len(part))
            att = torch.cat([torch.ones((len(part), P), dtype=torch.long), mask], 1).to(self.device)
            lp = torch.log_softmax(self.model(input_ids=ids.to(self.device), attention_mask=att, past_key_values=c,
                                              use_cache=True).logits.float(), -1)
            ids, mask = ids.to(lp.device), mask.to(lp.device)
            rest = (lp[:, :-1].gather(2, ids[:, 1:, None])[..., 0] * mask[:, 1:]).sum(1)
            out[s: s + len(part)] = (last.to(lp.device)[ids[:, 0]] + rest).cpu().numpy()
        return out

    def score(self, prefix: str, words: list[str], end: str) -> list[float]:
        """log p(word and its end mark | prefix). The first call with a long prefix checks the cache against a direct run
        and uses direct runs for this model if the two disagree."""
        if self.how is None and len(self.tok(prefix).input_ids) > 30:
            a, b = self.cached(prefix, words[:8], end), self.direct(prefix, words[:8], end)
            d = np.abs(a - b)
            # bf16 rounding moves single scores a little; a real cache fault moves them by several nats
            self.how = "cached" if d.mean() < 0.35 and d.max() < 1.0 else "direct"
            print(f"  cache check: mean difference {d.mean():.3f}, largest {d.max():.3f}; using {self.how} runs", flush=True)
        return [float(x) for x in (self.direct if self.how == "direct" else self.cached)(prefix, words, end)]

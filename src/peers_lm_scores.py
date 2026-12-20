"""Language-model scores of the PEERS words (written by plaintext.run). CPU only.

    python src/peers_lm_scores.py errors SCORES_DIR OUT_DIR     does a model expect the words people really said by mistake?
    python src/peers_lm_scores.py lures  SCORES_DIR OUT_DIR     writes word_scores files for e1_lm_models.py

SCORES_DIR holds the folders errors/ and lures/. The first command needs data/peers_errors.jsonl (make_peers.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
B = 4000


def win(a, b):
    return 1.0 if a > b else 0.5 if a == b else 0.0


def errors(root: Path, out: Path):
    ev = pd.DataFrame([json.loads(x) for x in (DATA / "peers_errors.jsonl").read_text(encoding="utf-8").splitlines()])
    ev = ev.set_index("id")[["subject", "n_others"]]
    rng, rows = np.random.default_rng(0), []
    for d in sorted((root / "errors").iterdir()):
        t = pd.concat([pd.read_csv(f) for f in sorted(d.glob("part*.csv.gz"))])
        t["pull"] = t.lp_list - t.lp_none
        t = t[t.event.map(ev.n_others) > 0]                      # words that nobody else said cannot be matched fairly
        for what in ("pull", "lp_list", "lp_none"):
            r = t.pivot_table(index="event", columns="said", values=what, aggfunc=list)
            v = pd.Series([np.mean([win(a[0], x) for x in b]) for a, b in zip(r[1], r[0])], index=r.index)
            per = v.groupby(v.index.map(ev.subject)).agg(["sum", "size"]).to_numpy()
            i = rng.integers(0, len(per), (B, len(per)))
            b = per[i, 0].sum(1) / per[i, 1].sum(1)
            rows.append(dict(model=d.name, score=what, errors=len(v), people=len(per), said_word_ranked_higher=per[:, 0].sum() / per[:, 1].sum(),
                             low=np.percentile(b, 2.5), high=np.percentile(b, 97.5)))
    t = pd.DataFrame(rows)
    t.to_csv(out / "errors.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string())


def lures(root: Path, out: Path):
    for d in sorted((root / "lures").iterdir()):
        t = pd.concat([pd.read_csv(f) for f in sorted(d.glob("part*.csv.gz"))])
        t = t.assign(kind="lure", pmi=t.lp_list - t.lp_none)[["subject", "session", "word", "kind", "lp_list", "lp_none", "pmi"]]
        (out / d.name).mkdir(parents=True, exist_ok=True)
        t.to_csv(out / d.name / "word_scores_0of1.csv.gz", index=False)
        print(f"{d.name}: {len(t)} words -> {out / d.name}")


if __name__ == "__main__":
    o = Path(sys.argv[3])
    o.mkdir(parents=True, exist_ok=True)
    {"errors": errors, "lures": lures}[sys.argv[1]](Path(sys.argv[2]), o)

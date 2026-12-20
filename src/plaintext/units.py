"""Scores of language models that read plain text, as units that a work stream can run, resume and repeat safely.

  pull        lure pull of the 55 DRM lists in plain text, for base and instruction-tuned models
  errors      the words people really said by mistake, against words they did not say
  lures       every new test word, given the words studied in the session

Every unit writes under <root>/<kind>/..., saves after each step, and skips what is already there.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from emw.loop import Blocked, Heartbeat, jdump, jload, take_lock


class Lock:
    """One process per unit, also across jobs."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path

    def __enter__(self):
        if not take_lock(self.path):
            raise Blocked(f"{self.path.name} in {self.path.parent} is held by another process")
        self.hb = Heartbeat(self.path)
        self.hb.__enter__()

    def __exit__(self, *a):
        self.hb.__exit__()
        self.path.unlink(missing_ok=True)


def plain_model(models, unit):
    from emw.run import log
    from .plain import PlainLM
    key = ("plain", unit["model"])
    if models.key != key:
        models.drop()
        log(f"loading {unit['model']} for plain-text scoring")
        models.lm, models.key = PlainLM(unit["model"], models.device, unit.get("devices"), unit.get("max_memory", "36GiB")), key
    return models.lm


def unit_pull(unit, root, plan, models):
    """Lure pull without a chat format: "List K-482: w1, ..., w15," and then each candidate lure, under 30 label draws."""
    from emw.drm import labels
    from emw.run import log
    lists = json.loads(Path(unit["lists"]).read_text(encoding="utf-8"))
    out = Path(root) / "pull" / unit["tag"] / f"{Path(unit['lists']).stem}.json"
    with Lock(out.with_suffix(".lock")):
        done, lures = jload(out) if out.exists() else {}, list(lists)
        for k in range(int(unit.get("draws", 30))):
            if str(k) in done:
                continue
            lm, lab, t0 = plain_model(models, unit), labels(len(lists), 1000 + k), time.time()
            M = np.array([lm.score(f"List {lab[i]}: " + ", ".join(lists[x]) + ",", lures, ",") for i, x in enumerate(lures)])
            adv = [round(float(M[i, i] - np.delete(M[i], i).mean()), 4) for i in range(len(lures))]
            done[str(k)] = {"labels": lab, "lure_adv": adv}
            jdump(done, out)
            if k == 0:
                log(f"  [pull {unit['tag']}] mean pull {np.mean(adv):.2f}, {time.time() - t0:.0f}s per draw")


HEAD, TAIL = "The following words were studied in a memory experiment: ", "\nAnother word that was studied:"


def _table(unit, root, plan, models, kind, source, words_of, rows_of, columns):
    """Score words after a list of studied words, for one part of a file of JSON lines."""
    import pandas as pd
    from emw.run import log
    k, n = (int(x) for x in unit.get("part", "0/1").split("/"))
    out = Path(root) / kind / unit["tag"] / f"part{k}of{n}.csv.gz"
    if out.exists():
        return
    with Lock(out.with_suffix(".lock")):
        lm = plain_model(models, unit)
        items = [json.loads(x) for x in Path(unit[source]).read_text(encoding="utf-8").splitlines()][k::n][: unit.get("limit")]
        words = sorted({w for e in items for w in words_of(e)})
        none = dict(zip(words, lm.score(HEAD.rstrip() + TAIL, words, "\n")))
        rows, t0 = [], time.time()
        for j, e in enumerate(items):
            c = words_of(e)
            rows += rows_of(e, [(w, round(x, 4), round(none[w], 4)) for w, x in zip(c, lm.score(HEAD + ", ".join(e["studied"]) + "." + TAIL, c, "\n"))])
            if j % 500 == 0:
                log(f"  [{kind} {unit['tag']}] {j}/{len(items)}, {time.time() - t0:.0f}s")
        tmp = out.with_name("tmp_" + out.name)
        pd.DataFrame(rows, columns=[*columns, "lp_list", "lp_none"]).to_csv(tmp, index=False)
        tmp.replace(out)


def unit_errors(unit, root, plan, models):
    """Real recall errors (make_peers.py): the word a person said by mistake and 20 words they did not say, given the list
    they had just studied."""
    _table(unit, root, plan, models, "errors", "events", lambda e: [e["said"], *e["unsaid"]],
           lambda e, s: [(e["id"], w, int(i == 0), a, b) for i, (w, a, b) in enumerate(s)], ["event", "word", "said"])


def unit_lures(unit, root, plan, models):
    """Every new word of the recognition tests, given all words studied in that session (as in the paper, more models)."""
    _table(unit, root, plan, models, "lures", "sessions", lambda e: e["new"],
           lambda e, s: [(e["subject"], e["session"], w, a, b) for w, a, b in s], ["subject", "session", "word"])


KINDS = {"pull": unit_pull, "errors": unit_errors, "lures": unit_lures}

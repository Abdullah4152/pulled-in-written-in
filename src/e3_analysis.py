"""E3: is a self-produced false memory recollected or only familiar? (PEERS ltpFR recognition-test EEG)

Input: <session>_recog.npz (amps: items x channels x 3 windows, microvolts; windows 300-500, 500-800,
800-1200 ms) and <session>_recog_labels.csv from e2_eeg_features.py --mode erp (or both).

Conditions: FA_spoken (new word the person had wrongly spoken in an earlier recall, called "old"), FA_other (other
new word called "old"), HIT (studied word called "old"), CR (new word called "new").

Fixed before any false-alarm contrast was looked at (13 December; chosen on the old/new effect, HIT minus CR,
only, on the first half of the sessions):
- Regions a priori (EGI HydroCel 128): frontal midline around Fz/FCz for 300-500 ms (familiarity, FN400);
  centro-parietal around Pz for 500-800 ms (recollection, late positive component) and 800-1200 ms (monitoring).
- No item is dropped. Within each session the region amplitudes are winsorised at the 2.5th and 97.5th
  percentiles (a 100 microvolt item cut removed 55% of items and did not strengthen the old/new effect).
- Sessions with a channel count other than 124 are left out: the 124-channel sessions share one channel order
  (they differ only in whether slot 25 holds E25 or E26, both beside the eye).
Primary test: item-level linear mixed model, amplitude ~ condition + (1 | participant), on every participant with
at least one FA_spoken; contrasts FA_spoken - FA_other, FA_spoken - HIT, FA_other - CR, HIT - CR (positive control).
Secondary: per participant (at least 3 FA_spoken) the difference of condition medians, bootstrap interval.

    python e3_analysis.py --feat DIR [DIR ...] --names E2_FEATURE.npz --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

N_CH = 124
FRONT = ["E4", "E5", "E6", "E10", "E11", "E12", "E16", "E18", "E19", "E20"]
PAR = ["E54", "E55", "E61", "E62", "E67", "E72", "E77", "E78", "E79"]
MEASURES = {"front_300_500": ("front", 0), "par_500_800": ("par", 1), "par_800_1200": ("par", 2)}


def channel_index(names_file: str) -> dict:
    """Positions of the regions' channels, from an E2 feature file of the same 124-channel layout."""
    names = [str(c) for c in np.load(names_file)["channels"]]
    if len(names) != N_CH:
        raise SystemExit(f"{names_file} has {len(names)} channels, not {N_CH}")
    return {"front": [names.index(c) for c in FRONT if c in names], "par": [names.index(c) for c in PAR if c in names]}


def load(dirs, idx):
    rows, skipped = [], 0
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "*_recog.npz"), recursive=True)):
            lab_p = f.replace("_recog.npz", "_recog_labels.csv")
            if not os.path.exists(lab_p):
                continue
            a = np.load(f)["amps"]
            if a.shape[1] != N_CH:
                skipped += 1
                continue
            lab = pd.read_csv(lab_p)
            if len(lab) != len(a) or not len(lab):
                continue
            cond = np.full(len(lab), "", dtype=object)
            cond[((lab.type == "target") & (lab.old == 1)).values] = "HIT"
            cond[((lab.type == "lure") & (lab.old == 0)).values] = "CR"
            cond[((lab.type == "lure") & (lab.old == 1) & (lab.n_spoken > 0)).values] = "FA_spoken"
            cond[((lab.type == "lure") & (lab.old == 1) & (lab.n_spoken == 0)).values] = "FA_other"
            out = pd.DataFrame({"subject": str(lab.subject.iloc[0]), "session": os.path.basename(f)[:-10],
                                "cond": cond, "word": lab.word.values})
            for m, (roi, w) in MEASURES.items():
                x = np.nanmean(a[:, idx[roi], w], 1)
                lo, hi = np.nanpercentile(x, [2.5, 97.5])
                out[m] = np.clip(x, lo, hi)
            rows.append(out[out.cond != ""])
    return pd.concat(rows, ignore_index=True), skipped


def mixed(d: pd.DataFrame, m: str) -> dict:
    import statsmodels.formula.api as smf
    x = d.dropna(subset=[m])
    res = {}
    for ref, wanted in (("FA_other", ("FA_spoken",)), ("CR", ("FA_other", "HIT")), ("HIT", ("FA_spoken",))):
        fit = smf.mixedlm(f"{m} ~ C(cond, Treatment('{ref}'))", x, groups=x.subject).fit(reml=True, method="lbfgs")
        ci = fit.conf_int()
        for c in wanted:
            k = f"C(cond, Treatment('{ref}'))[T.{c}]"
            if k in fit.params:
                res[f"{c}_minus_{ref}"] = {"uV": round(float(fit.params[k]), 3),
                                           "ci95": [round(float(ci.loc[k, 0]), 3), round(float(ci.loc[k, 1]), 3)],
                                           "p": float(f"{fit.pvalues[k]:.3g}")}
    return res


def paired(d: pd.DataFrame, m: str, min_fa: int, rng) -> dict:
    med = d.groupby(["subject", "cond"])[m].median().unstack()
    n = d[d.cond == "FA_spoken"].groupby("subject").size()
    keep = n[n >= min_fa].index.intersection(med.dropna(subset=["FA_other", "HIT", "CR"]).index)
    out = {"participants": int(len(keep))}
    for a, b in (("FA_spoken", "FA_other"), ("FA_spoken", "HIT"), ("HIT", "CR")):
        x = (med.loc[keep, a] - med.loc[keep, b]).to_numpy()
        if len(x) > 2:
            bs = [rng.choice(x, len(x)).mean() for _ in range(5000)]
            out[f"{a}_minus_{b}"] = {"uV": round(float(x.mean()), 3),
                                     "ci95": [round(float(np.percentile(bs, q)), 3) for q in (2.5, 97.5)]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", nargs="+", required=True)
    ap.add_argument("--names", required=True, help="an E2 feature .npz with the 124 channel names")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-fa-spoken", type=int, default=3)
    ap.add_argument("--control-only", action="store_true", help="report the HIT - CR positive control only")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    d, skipped = load(a.feat, channel_index(a.names))
    have = d[d.cond == "FA_spoken"].subject.unique()
    dm = d[d.subject.isin(have)]
    res = {"sessions": int(d.session.nunique()), "sessions_left_out_for_channel_count": skipped,
           "participants": int(d.subject.nunique()), "participants_with_spoken_false_alarm": int(len(have)),
           "items_by_condition": d.cond.value_counts().to_dict(),
           "fa_spoken_items_in_model": int((dm.cond == "FA_spoken").sum()), "regions": {"front": FRONT, "par": PAR}}
    for m in MEASURES:
        if a.control_only:
            import statsmodels.formula.api as smf
            x = d[d.cond.isin(["HIT", "CR"])]
            fit = smf.mixedlm(f"{m} ~ C(cond, Treatment('CR'))", x, groups=x.subject).fit(reml=True, method="lbfgs")
            k = "C(cond, Treatment('CR'))[T.HIT]"
            res[m] = {"HIT_minus_CR_all_participants": {"uV": round(float(fit.params[k]), 3), "p": float(f"{fit.pvalues[k]:.3g}")}}
            continue
        res[m] = {"mixed_model": mixed(dm, m), "paired_medians": paired(d, m, a.min_fa_spoken, rng),
                  "condition_means_uV": dm.groupby("cond")[m].mean().round(3).to_dict()}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / ("e3_control.json" if a.control_only else "e3_summary.json")).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

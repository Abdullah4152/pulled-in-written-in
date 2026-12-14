"""E2 and E4, step 1: brain activity just before each spoken word in PEERS ltpFR sessions (OpenNeuro ds004395).

For every word a participant says during free recall, take scalp EEG in the 500 ms before speech onset (before
any mouth-muscle activity) and compute Morlet wavelet power at 10 frequencies from 3 to 135 Hz (skipping the
60 Hz line frequency and its harmonic) on every EEG channel, average-referenced. Each recording is streamed:
downloaded to local disk, segments read, file deleted. One output file per session.

Labels saved with every spoken word: correct / prior-list intrusion (PLI) / extra-list intrusion (ELI); for ELIs,
whether the same word is spoken again later in the session, whether it later appears as a recognition lure, and
the response and confidence to it there. The analysis (step 2) asks whether pre-speech activity at an erroneous
recall predicts that the error is re-stored (said again, or later judged "old"), with correct recall versus
intrusion as the positive control (Li, Pazdera & Kahana 2024, AUC 0.57 to 0.59).

    python e2_eeg_features.py --sessions sessions.txt --part 3 --parts 34 --out DIR
sessions.txt: lines "LTP093 1" (participant, session).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://s3.amazonaws.com/openneuro.org/ds004395"
FREQS = np.array([3, 5, 8, 12, 18, 28, 45, 75, 95, 135], dtype=float)
PRE, POST, BUF = 0.5, 0.0, 1.5          # analysis window [-0.5, 0] s; 1.5 s buffer each side for the wavelets
# E3: brain responses to each word of the final recognition test. Mean amplitude (low-pass 30 Hz, average reference,
# baseline -200 to 0 ms) in three windows: early frontal familiarity (FN400, 300-500 ms), parietal recollection
# (late positive component, 500-800 ms), late frontal monitoring (800-1200 ms)
ERP_WINDOWS = [(0.3, 0.5), (0.5, 0.8), (0.8, 1.2)]
ERP_PAD = 0.6


def fetch(url: str, dst: Path, tries: int = 4) -> bool:
    for k in range(tries):
        try:
            tmp = dst.with_suffix(dst.suffix + ".part")
            with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
            tmp.replace(dst)
            return True
        except Exception as e:  # noqa: BLE001
            print("  fetch retry", k, type(e).__name__, str(e)[:80], flush=True)
            time.sleep(10 * (k + 1))
    return False


def label_recalls(ev: pd.DataFrame) -> pd.DataFrame:
    w = ev[ev.trial_type == "WORD"]
    lists = {int(t): set(str(x).upper() for x in g.item_name) for t, g in w.groupby("trial")}
    studied_at = {}
    for L in sorted(lists):
        for x in lists[L]:
            studied_at.setdefault(x, L)
    lure_resp = {}
    for _, r in ev[ev.trial_type == "RECOG_LURE"].iterrows():
        lure_resp[str(r.item_name).upper()] = (r.recog_resp, r.recog_conf)
    rec = ev[ev.trial_type == "REC_WORD"].sort_values("onset").copy()
    rows, seen_eli = [], {}
    for idx, r in rec.iterrows():
        x, L = str(r.item_name).upper(), int(r.trial)
        if not x or x in ("NAN", "<>"):
            continue
        if x in lists.get(L, set()):
            kind = "correct"
        elif x in studied_at and studied_at[x] < L:
            kind = "pli"
        else:
            kind = "eli"
        rows.append({"row": idx, "list": L, "word": x, "kind": kind, "sample": int(r["sample"]),
                     "onset": float(r.onset)})
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d["n_said_before"] = d.groupby("word").cumcount()
    total = d.groupby("word").word.transform("size")
    d["said_again_later"] = (total - d.n_said_before - 1 > 0).astype(int)
    d["later_lure"] = d.word.map(lambda x: int(x in lure_resp))
    d["lure_old"] = d.word.map(lambda x: lure_resp[x][0] if x in lure_resp else np.nan)
    d["lure_conf"] = d.word.map(lambda x: lure_resp[x][1] if x in lure_resp else np.nan)
    # output position within its list's recall period, a known confound (errors come late)
    d["outpos"] = d.groupby("list").cumcount()
    return d


def recognition_erps(raw, picks, ev, lab, sub, ses, stem: Path, eog_picks=()) -> int:
    """Mean ERP amplitude per recognition item, channel and window; saved as <stem>_recog.npz / _recog_labels.csv.

    Low-pass 30 Hz; eye activity removed by regression on the EOG channels (Croft and Barry 2000: one weight per
    EEG and EOG channel, fitted by least squares over all epochs of the session); bad channels (robust z of their
    amplitude spread above 4, or flat) left out of the average reference and stored as NaN; baseline -200 to 0 ms. Each item also gets its largest absolute amplitude over the
    good channels from -200 to 1200 ms, so the analysis can drop items with blinks or movement (usual cut 100 uV)."""
    import mne
    sf = raw.info["sfreq"]
    said = lab[lab.kind == "eli"].groupby("word").size().to_dict()
    pli = set(lab[lab.kind == "pli"].word)
    recalled = set(lab[lab.kind == "correct"].word)
    rec = ev[ev.trial_type.isin(["RECOG_TARGET", "RECOG_LURE"])]
    a0, a1 = int((0.2 + ERP_PAD) * sf), int((1.2 + ERP_PAD) * sf)
    rows, segs = [], []
    for _, r in rec.iterrows():
        if pd.isna(r.get("sample")):
            continue
        start, stop = int(r["sample"]) - a0, int(r["sample"]) + a1
        if start < 0 or stop > raw.n_times:
            continue
        x = raw.get_data(picks=list(picks) + list(eog_picks), start=start, stop=stop).astype(np.float64)
        segs.append(mne.filter.filter_data(x, sf, None, 30.0, verbose="error").astype(np.float32))
        w = str(r.item_name).upper()
        rows.append({"word": w, "type": "lure" if r.trial_type == "RECOG_LURE" else "target",
                     "old": r.recog_resp, "conf": r.recog_conf, "n_spoken": said.get(w, 0),
                     "recalled": int(w in recalled), "pli": int(w in pli), "subject": sub, "session": ses})
    if not segs:
        return 0
    X = np.stack(segs)                                           # items x channels x time (volts)
    t = np.arange(X.shape[2]) / sf - (0.2 + ERP_PAD)
    core = (t >= -0.2) & (t < 1.2)
    n_e = len(eog_picks)
    if n_e:
        X, V = X[:, :-n_e], X[:, -n_e:]
        X = X - X[:, :, (t >= -0.2) & (t < 0)].mean(axis=2, keepdims=True)
        V = V - V[:, :, (t >= -0.2) & (t < 0)].mean(axis=2, keepdims=True)
        Vf = V[:, :, core].transpose(1, 0, 2).reshape(n_e, -1).astype(np.float64)      # eog x samples
        Xf = X[:, :, core].transpose(1, 0, 2).reshape(X.shape[1], -1).astype(np.float64)
        B = np.linalg.lstsq(Vf.T, Xf.T, rcond=None)[0]                                  # eog x eeg
        X = X - np.einsum("ec,iet->ict", B, V).astype(np.float32)
    spread = np.median(X[:, :, core].std(axis=2), axis=0)          # per channel, typical within-epoch spread
    med = np.median(spread)
    mad = np.median(np.abs(spread - med)) * 1.4826 + 1e-12
    bad = ((spread - med) / mad > 4) | (spread < 0.1 * med)
    good = ~bad
    X = X - X[:, good].mean(axis=1, keepdims=True)                 # average reference over good channels
    X = X - X[:, :, (t >= -0.2) & (t < 0)].mean(axis=2, keepdims=True)
    amps = np.stack([X[:, :, (t >= lo) & (t < hi)].mean(axis=2) for lo, hi in ERP_WINDOWS], axis=2) * 1e6
    amps[:, bad] = np.nan
    peak = np.abs(X[:, good][:, :, core]).max(axis=(1, 2)) * 1e6
    np.savez_compressed(f"{stem}_recog.npz", amps=amps.astype(np.float32), peak_uv=peak.astype(np.float32),
                        bad_channels=bad, windows=np.array(ERP_WINDOWS))
    pd.DataFrame(rows).to_csv(f"{stem}_recog_labels.csv", index=False)
    return len(rows)


MODE = "both"     # "recall": pre-speech power only; "erp": recognition responses only; "both"


def session_features(sub: str, ses: int, work: Path, out: Path) -> dict:
    import mne
    tag = f"sub-{sub}_ses-{ses}_task-ltpFR"
    res_path = out / (f"{tag}_recog.npz" if MODE == "erp" else f"{tag}.npz")
    if res_path.exists():
        return {"session": tag, "skipped": "done"}
    ev_p = work / f"{tag}_events.tsv"
    if not fetch(f"{BASE}/sub-{sub}/ses-{ses}/eeg/{tag}_events.tsv", ev_p):
        return {"session": tag, "error": "events"}
    ev = pd.read_csv(ev_p, sep="\t", low_memory=False)
    lab = label_recalls(ev)
    if lab.empty or "sample" not in ev:
        return {"session": tag, "error": "no recalls"}
    edf = work / f"{tag}_eeg.edf"
    t0 = time.time()
    if not fetch(f"{BASE}/sub-{sub}/ses-{ses}/eeg/{tag}_eeg.edf", edf):
        return {"session": tag, "error": "edf"}
    t_dl = time.time() - t0
    try:
        raw = mne.io.read_raw_edf(edf, preload=False, verbose="error")
        ch_p = work / f"{tag}_channels.tsv"
        eeg_names, eog_names = None, set()
        if fetch(f"{BASE}/sub-{sub}/ses-{ses}/eeg/{tag}_channels.tsv", ch_p):
            ch = pd.read_csv(ch_p, sep="\t")
            ok = ch[(ch["type"].str.upper() == "EEG") & (ch.get("status", "good") != "bad")]
            eeg_names = set(ok["name"].astype(str))
            eog_names = set(ch[ch["type"].str.upper() == "EOG"]["name"].astype(str))
            ch_p.unlink(missing_ok=True)
        picks = [i for i, c in enumerate(raw.ch_names)
                 if (c in eeg_names if eeg_names else not c.upper().startswith(("EOG", "STATUS", "TRIG")))]
        if not picks:                     # channel table names that do not match the recording: pick by name
            picks = [i for i, c in enumerate(raw.ch_names)
                     if not c.upper().startswith(("EOG", "EXG", "STATUS", "TRIG", "STI", "ECG", "EMG"))]
        sf = raw.info["sfreq"]
        n_pre, n_buf = int(PRE * sf), int(BUF * sf)
        eog_picks = [i for i, c in enumerate(raw.ch_names) if c in eog_names]
        if MODE == "erp":
            n_erp = recognition_erps(raw, picks, ev, lab, sub, ses, out / tag, eog_picks)
            return {"session": tag, "n_erp": n_erp, "download_s": round(t_dl, 1), "total_s": round(time.time() - t0, 1)}
        segs, keep = [], []
        for i, r in lab.iterrows():
            a = r["sample"] - n_pre - n_buf
            b = r["sample"] + int(POST * sf) + n_buf
            if a < 0 or b > raw.n_times:
                continue
            x = raw.get_data(picks=picks, start=a, stop=b)
            segs.append(x)
            keep.append(i)
        if not segs:
            return {"session": tag, "error": "no segments"}
        win = slice(n_buf, n_buf + n_pre)
        F = []
        for c0 in range(0, len(segs), 16):              # in chunks: the full array would need several GB
            X = np.stack(segs[c0:c0 + 16])              # events x channels x time (volts)
            X = X - X.mean(axis=1, keepdims=True)       # average reference
            P = mne.time_frequency.tfr_array_morlet(X, sfreq=sf, freqs=FREQS, n_cycles=np.clip(FREQS / 2, 3, 7),
                                                    output="power", n_jobs=1, verbose="error")
            F.append(np.log10(P[..., win].mean(-1) + 1e-30).astype(np.float32))   # events x channels x freqs
            del P, X
        F = np.concatenate(F)
        lab = lab.loc[keep].reset_index(drop=True)
        np.savez_compressed(res_path, feats=F, freqs=FREQS, channels=np.array([raw.ch_names[i] for i in picks]))
        lab.assign(subject=sub, session=ses).to_csv(out / f"{tag}_labels.csv", index=False)
        n_erp = recognition_erps(raw, picks, ev, lab, sub, ses, out / tag, eog_picks) if MODE == "both" else 0
        return {"session": tag, "n": int(len(lab)), "n_erp": n_erp, "n_eli": int((lab.kind == "eli").sum()),
                "n_pli": int((lab.kind == "pli").sum()), "download_s": round(t_dl, 1),
                "total_s": round(time.time() - t0, 1)}
    finally:
        edf.unlink(missing_ok=True)
        ev_p.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="tmp_eeg")
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--mode", choices=["recall", "erp", "both"], default="both")
    a = ap.parse_args()
    globals()["MODE"] = a.mode
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    sess = [l.split() for l in Path(a.sessions).read_text().splitlines() if l.strip()]
    mine = sess[a.part::a.parts]
    t0, log = time.time(), []
    print(f"part {a.part}/{a.parts}: {len(mine)} sessions", flush=True)
    for k, (sub, ses) in enumerate(mine):
        if (time.time() - t0) / 3600 > a.hours:
            print("time budget reached", flush=True)
            break
        try:
            r = session_features(sub, int(ses), work, out)
        except Exception as e:  # noqa: BLE001
            r = {"session": f"{sub}-{ses}", "error": f"{type(e).__name__}: {str(e)[:120]}"}
        log.append(r)
        print(f"[{(time.time() - t0) / 60:6.1f}m] {k + 1}/{len(mine)} {r}", flush=True)
        (out / f"log_part{a.part}.json").write_text(json.dumps(log))


if __name__ == "__main__":
    main()

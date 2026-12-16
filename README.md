# Pulled In, Then Written In

Code and saved results for the paper

**Pulled In, Then Written In: How a Recall Error Becomes a False Memory**<br>
Abdullah Mohammad, Mohamed bin Zayed University of Artificial Intelligence

![Overview of the study](results/figures/fig_teaser.png)

A recall error does not stay an error. **Study 1** uses seven open language models to measure how strongly each of 55
classic DRM word lists points to its missing word ("lure pull"), and compares it with human false memory. **Study 2**
follows spontaneous recall errors in the PEERS free-recall data (236 people, 3,632 sessions): new words that people had
said aloud as errors are later judged "studied" more than three times as often as other new words. **Study 3** reads
the scalp EEG in the half-second before each error is spoken: errors can be told from correct recalls, though no better
than by the timing of the word, and an exploratory analysis links slightly lower low-frequency power to errors that are
said again. All results are correlational.

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | Lure-pull scoring (`emw/` and `plan_lure_pull.json`), the analyses of the three studies, and the figure and table scripts |
| `results/` | Saved results behind the paper: lure-pull scores of the seven models, the summaries of each study, the session lists, the appendix table and the figures |

## Setup

```bash
pip install -r requirements.txt
```

Lure-pull scoring needs a GPU; everything else runs on a CPU. The figures use Google Sans when its `.ttf` files are put
in a `fonts/` folder at the top of the repository (not included); otherwise they fall back to DejaVu Sans.

### External data (not included)

- **DRM norms** for the 55 lists: the supplementary spreadsheet of Chang et al. (2025, *Behavior Research Methods*),
  saved as `data/drm55/55 DRM list-Supplementary Material-08-16-24.xlsx`. Study 1 and Figure 2 need it.
- **PEERS** (Kahana et al., 2024), OpenNeuro [ds004395](https://openneuro.org/datasets/ds004395), CC0.
  `python src/peers_fetch.py` downloads the behavioural event files to `data/peers/beh/`; the EEG scripts stream
  the recordings they need.

## Reproduce the figures and the tables from the saved results

```bash
python src/make_figures.py      # Figures 1-4 -> results/figures/
python src/make_tables.py       # appendix tables -> results/tables/
```

## Re-run the analyses

**Study 1 (lure pull).** Score the 55 lists in each model (GPU), then compare with the norms:

```bash
PYTHONPATH=src python -m emw.run --plan src/plan_lure_pull.json --stream 0
python src/h8b_norms.py --norms "data/drm55/55 DRM list-Supplementary Material-08-16-24.xlsx" --root results/lure_pull --out results/h8b
python src/h8b_semantic.py --norms "data/drm55/55 DRM list-Supplementary Material-08-16-24.xlsx" --summary results/h8b/h8b_summary.json --cache HF_CACHE_DIR --out results/h8b/h8b_semantic.json
python src/h8b_heldout.py --norms "data/drm55/55 DRM list-Supplementary Material-08-16-24.xlsx" --h8b results/h8b --out results/h8b
```

**Study 2 (spoken errors at the recognition test).**

```bash
python src/peers_fetch.py
python src/e1_restorage.py --beh data/peers/beh --out results/e1
python src/peers_studied.py --beh data/peers/beh --out results/e1
python src/word_scores.py --e1 results/e1 --studied results/e1/e1_studied.csv.gz --model Qwen/Qwen3-4B-Base --out results/word_scores
python src/e1_lm_control.py --e1 results/e1 --scores results/word_scores --out results/e1_lm_control
python src/e1_exposure.py --beh data/peers/beh --e1 results/e1 --scores results/word_scores --out results/e1_exposure
```

**Study 3 (pre-speech EEG) and the recognition-test brain responses.** Feature extraction runs in parts:

```bash
python src/e2_eeg_features.py --sessions results/sessions_eeg.txt --part K --parts N --out features   # K = 0 .. N-1
python src/e2_repeat.py --feat features --beh data/peers/beh --out results/e2_repeat
```

The recognition-test responses (Appendix B) use the same feature script on `results/sessions_recognition_erp.txt`
(`--mode erp`), then `python src/e3_analysis.py --feat features --names FEATURE.npz --out results/e3`. Each script
explains its inputs and outputs at the top.

## Changes

- **17 December 2026.** Study 3 counted a word as "said again" even when it had been studied in a later list and was then
  correctly recalled. `e2_repeat.py` corrects this: about one first-time error in eighteen returns (not one in eleven),
  and the link with theta power is a little smaller and not specific to theta. The first version is in the git history.
  Also new: a comparison with the timing of the word, a Study 2 control for words studied in earlier sessions,
  intervals that resample people, and corrected tests and left-out lists for Study 1.

## License

MIT (see `LICENSE`). PEERS is CC0. The language models are used under their own licenses (Gemma terms of use;
Apache 2.0 for Qwen3 and OLMo 3; the Llama 3.1 Community License).

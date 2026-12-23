# Pulled In, Then Written In

Code and saved results for the paper

**Pulled In, Then Written In: How a Recall Error Becomes a False Memory**<br>
Abdullah Mohammad, Mohamed bin Zayed University of Artificial Intelligence

![Overview of the study](results/figures/fig_teaser.png)

We follow the recall error from start to end.

- **Study 1, pulled in.** A language-model score measures how strongly each of 55 classic DRM word lists points to its
  missing word ("lure pull"). It tracks which lists fool people in all nine models.
- **Study 2, said aloud.** In 219 people, scalp EEG in the half-second before speech tells a coming error from a correct
  recall, also when the two are matched in timing.
- **Study 3, written in.** Minutes later, new words that people had said aloud as errors are called "old" 57% of the time,
  against 17% for other new words (PEERS free-recall data, 236 people).

All results are correlational.

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | Lure-pull scoring (`emw/`, `plaintext/` and the run plans `plan*.json`), the analyses of the three studies, and the figure and table scripts |
| `results/` | Saved results behind the paper: scores of all models, the summaries of each study, the session lists, the tables and the figures |

| Study | Scripts | Results |
|---|---|---|
| 1 Pulled in | `h8b_*.py`, `peers_lm_scores.py`, `e1_errors_vectors.py` | `lure_pull/`, `plain_text/`, `h8b/`, `h8b_plain/`, `e1_errors/` |
| 2 Said aloud | `e2_*.py`, `e3_analysis.py` (recognition-test responses, appendix) | `e2_repeat/`, `e3/`, `sessions_*.txt` |
| 3 Written in | `e1_restorage.py`, `e1_lm_control.py`, `e1_exposure.py`, `e1_lm_models.py` | `e1/`, `e1_lm_control/`, `e1_exposure/`, `e1_lm_models/` |

## Setup

```bash
pip install -r requirements.txt
```

Scoring with language models needs a GPU; everything else runs on a CPU. The figures use Google Sans when its `.ttf` files
are put in a `fonts/` folder at the top of the repository (not included); otherwise they fall back to DejaVu Sans.

### External data (not included)

- **DRM norms** for the 55 lists: the supplementary spreadsheet of Chang et al. (2025, *Behavior Research Methods*),
  saved as `data/drm55/55 DRM list-Supplementary Material-08-16-24.xlsx`. Study 1 and the figures need it.
- **PEERS** (Kahana et al., 2024), OpenNeuro [ds004395](https://openneuro.org/datasets/ds004395), CC0.
  `python src/peers_fetch.py` downloads the behavioural event files to `data/peers/beh/`; the EEG scripts stream
  the recordings they need.

## Reproduce the figures and the tables from the saved results

```bash
python src/make_figures.py      # all figures -> results/figures/
python src/make_tables.py       # appendix tables -> results/tables/
```

## Re-run the analyses

**Study 1 (pulled in).** Score the 55 lists in each model (GPU), then compare with the norms:

```bash
PYTHONPATH=src python -m emw.run --plan src/plan_lure_pull.json --stream 0             # nine models, chat format
PYTHONPATH=src python -m plaintext.run --plan src/plan_plain_text.json --stream 0      # 18 models, plain text; PEERS words
NORMS="data/drm55/55 DRM list-Supplementary Material-08-16-24.xlsx"
python src/h8b_norms.py --norms "$NORMS" --root results/lure_pull --out results/h8b
python src/h8b_semantic.py --norms "$NORMS" --summary results/h8b/h8b_summary.json --cache HF_CACHE_DIR --out results/h8b/h8b_semantic.json
python src/h8b_heldout.py --norms "$NORMS" --h8b results/h8b --out results/h8b
python src/h8b_plain.py --norms "$NORMS" --pull results/plain_text/pull --chat results/h8b/h8b_summary.json --lists src/drm55_lists.json --out results/h8b_plain
```

The PEERS words need `data/peers_errors.jsonl` and `data/peers_sessions.jsonl`, which `python src/make_peers.py` writes after
the first three commands of Study 3. Everyday errors are then compared with

```bash
python src/peers_lm_scores.py errors results/plain_text results/e1_errors
python src/e1_errors_vectors.py --events data/peers_errors.jsonl --scores results/plain_text/errors --cache HF_CACHE_DIR --out results/e1_errors
```

**Study 2 (said aloud: EEG before speech) and the recognition-test responses.** Feature extraction runs in parts:

```bash
python src/e2_eeg_features.py --sessions results/sessions_eeg.txt --part K --parts N --out features   # K = 0 .. N-1
python src/e2_repeat.py --feat features --beh data/peers/beh --out results/e2_repeat
```

The recognition-test responses (appendix) use the same feature script on `results/sessions_recognition_erp.txt`
(`--mode erp`), then `python src/e3_analysis.py --feat features --names FEATURE.npz --out results/e3`.

**Study 3 (written in: the recognition test).**

```bash
python src/peers_fetch.py
python src/e1_restorage.py --beh data/peers/beh --out results/e1
python src/peers_studied.py --beh data/peers/beh --out results/e1
python src/word_scores.py --e1 results/e1 --studied results/e1/e1_studied.csv.gz --model Qwen/Qwen3-4B-Base --out results/word_scores
python src/e1_lm_control.py --e1 results/e1 --scores results/word_scores --out results/e1_lm_control
python src/e1_exposure.py --beh data/peers/beh --e1 results/e1 --scores results/word_scores --out results/e1_exposure
python src/peers_lm_scores.py lures results/plain_text results/word_scores_models
python src/e1_lm_models.py --e1 results/e1 --scores results/word_scores_models/* --out results/e1_lm_models
```

Each script explains its inputs and outputs at the top.

## Changes

- **23 December 2026.** Figures in a new style (black text, thin outlines); the numbers are unchanged.
- **21 December 2026.** Two more models in the chat format (nine in all), 18 base and tuned models with the lists as plain
  text, three base models on the words people really said, new figures. The studies are now numbered in the order of the
  story: Study 2 is the EEG before speech, Study 3 the recognition test (earlier the other way round).
- **17 December 2026.** The EEG study counted a word as "said again" even when it had been studied in a later list and was
  then correctly recalled. `e2_repeat.py` corrects this: about one first-time error in eighteen returns (not one in
  eleven), and the link with theta power is a little smaller and not specific to theta. The first version is in the git
  history. Also new: a comparison with the timing of the word, a control for words studied in earlier sessions, intervals
  that resample people, and corrected tests and left-out lists for Study 1.

## License

MIT (see `LICENSE`). PEERS is CC0. The language models are used under their own licenses (Gemma terms of use;
Apache 2.0 for Qwen3 and OLMo 3; the Llama 3.1 Community License).

"""Appendix tables for paper 2, written from saved results only.

Run: python src/make_tables.py
Writes to results/tables: tab_study1.tex, tab_heldout.tex, tab_plain.tex and tab_peers_lm.tex.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EXP = RES / "h8b"
OUT = RES / "tables"
OUT.mkdir(parents=True, exist_ok=True)
S = json.loads((EXP / "h8b_summary.json").read_text())
SEM = json.loads((EXP / "h8b_semantic.json").read_text())
MODELS = [("gemma-3-1b-it", "Gemma~3 1B"), ("qwen3-1.7b", "Qwen3 1.7B"), ("gemma-3-4b-it", "Gemma~3 4B"),
          ("olmo-3-7b-it", "OLMo~3 7B"), ("qwen3-8b", "Qwen3 8B"), ("llama-3.1-8b-it", "Llama~3.1 8B"),
          ("gemma-3-12b-it", "Gemma~3 12B"), ("qwen3-14b", "Qwen3 14B"), ("gemma-3-27b-it", "Gemma~3 27B")]


def f2(x):
    return f"{x:.2f}".replace("0.", ".", 1) if x >= 0 else f"$-${abs(x):.2f}".replace("0.", ".", 1)


def pts(v, ci):
    lo, hi = (100 * c for c in ci)
    lo_s = f"{lo:.1f}" if lo >= 0 else f"$-${abs(lo):.1f}"
    return f"{100 * v:.1f} [{lo_s}, {hi:.1f}]"


rows = []
for key, name in MODELS:
    a, b = S["model"][key + " (results)"], SEM["model"][key + " (results)"]
    s2, va = a["S2_beyond_MBAS"], b["v_all"]
    rows.append(" & ".join([
        name,
        f"{f2(a['P_false_recall']['spearman'])} [{f2(a['P_false_recall']['ci95'][0])}, {f2(a['P_false_recall']['ci95'][1])}]",
        f2(a["S1_false_recognition"]["spearman"]),
        pts(s2["model_coef_per_sd"], s2["coef_ci95"]),
        f"{f2(s2['r2_MBAS_plus_model'])}",
        pts(va["model_coef_per_sd"], va["ci95"]),
        f2(va["partial_spearman"]),
        f2(b["spearman_with_CDfreq"]),
        f2(b["spearman_with_sim_glove"]),
        f2(b["spearman_with_sim_minilm"]),
        f"{a['S3_split_half_between_draws']:.3f}".replace("0.", ".", 1),
    ]) + r" \\")
mbas = S["model"][MODELS[0][0] + " (results)"]["ref_MBAS_false_recall"]["spearman"]
r2b = S["model"][MODELS[0][0] + " (results)"]["S2_beyond_MBAS"]["r2_MBAS"]
tex = r"""\begin{table}[h]
\centering
\caption{Study~1, every model. $\rho$: Spearman correlation of lure pull with false recall \citep{roediger2001} and
false recognition \citep{chang2025} over the 55 lists. \emph{Beyond BAS}: extra false recall (percentage points) for
one standard deviation of lure pull in a regression that also holds backward association strength, and the variance
explained by both ($R^2$ with backward association alone: """ + f2(r2b) + r"""). \emph{Beyond all five}: the same with
backward association, gist strength, frequency and the two vector similarities, and the partial Spearman correlation.
The last four columns show that lure pull is not word frequency or vector similarity in disguise, and that it is stable
across the 30 list labels (split-half Spearman). Backward association alone correlates with false recall at
$\rho$ = """ + f2(mbas) + r""". Brackets: 95\% bootstrap intervals over lists (4,000 draws).}
\label{tab:study1}
\small
\setlength{\tabcolsep}{3.2pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccccc}
\toprule
 & \multicolumn{2}{c}{$\rho$ with people} & \multicolumn{2}{c}{beyond BAS} & \multicolumn{2}{c}{beyond all five}
 & \multicolumn{3}{c}{$\rho$ of lure pull with} & split \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}
model & false recall & false recog. & points per SD & $R^2$ & points per SD & partial $\rho$ & frequency & GloVe
 & MiniLM & half \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
(OUT / "tab_study1.tex").write_text(tex, encoding="utf-8")
print(tex)

# second table: left-out lists and corrected permutation tests (h8b_heldout.py)
HO = json.loads((EXP / "h8b_heldout.json").read_text())


def pv(p):
    return "$<$.001" if p < .001 else f"{p:.3f}".replace("0.", ".", 1)


rows = []
for key, name in MODELS:
    h = HO[key + " (results)"]
    rows.append(" & ".join([name, f2(h["q2_bas_pull"]), pv(h["p_beyond_bas"]), pv(h["p_beyond_bas_holm"]),
                            f2(h["q2_five_pull"]), pv(h["p_beyond_five"]), pv(h["p_beyond_five_holm"])]) + r" \\")
h0 = HO[MODELS[0][0] + " (results)"]
tex = r"""\begin{table}[h]
\centering
\caption{Study~1, stricter checks. \emph{Left-out $R^2$}: share of the variance in false recall that the regression with
lure pull predicts in a list that was left out of the fit. Without lure pull it is """ + f2(h0["q2_bas"]) + r""" for backward association
alone and """ + f2(h0["q2_five"]) + r""" for all five predictors. $p$: permutation test of lure pull with the other predictors held fixed
(20,000 permutations), before and after Holm correction over the nine models.}
\label{tab:heldout}
\small
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{with backward association} & \multicolumn{3}{c}{with all five predictors} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
model & left-out $R^2$ & $p$ & corrected $p$ & left-out $R^2$ & $p$ & corrected $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
(OUT / "tab_heldout.tex").write_text(tex, encoding="utf-8")
print(tex)

# third table: lists as plain text, base and instruction-tuned models (h8b_plain.py)
PL = json.loads((RES / "h8b_plain" / "h8b_plain.json").read_text())
NAME = {k: n for k, n in MODELS}


def cells(v):
    s2 = v["S2_beyond_MBAS"]
    r = v["P_false_recall"]
    return [f"{f2(r['spearman'])} [{f2(r['ci95'][0])}, {f2(r['ci95'][1])}]", f2(v["S1_false_recognition"]["spearman"]),
            pts(s2["model_coef_per_sd"], s2["coef_ci95"]), pv(v["p_beyond_bas"]), f2(v["p_beyond_bas_holm"]) if v["p_beyond_bas_holm"] < .995 else "1"]


part = {"base": [], "tuned": []}
for _, base, tuned, chat in PL["order"]:
    part["base"].append(" & ".join([NAME[chat], *cells(PL["model"][base])]) + r" \\")
    part["tuned"].append(" & ".join([NAME[chat], *cells(PL["model"][tuned])]) + r" \\")
tex = r"""\begin{table}[h]
\centering
\caption{Study~1 with the lists as plain text. Columns as in Table~\ref{tab:study1}; $p$: permutation test of lure pull
with backward association held fixed (20,000 permutations), before and after Holm correction over the 18 models.}
\label{tab:plain}
\small
\begin{tabular}{lccccc}
\toprule
 & \multicolumn{2}{c}{$\rho$ with people} & \multicolumn{3}{c}{beyond backward association} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}
model & false recall & false recog. & points per SD & $p$ & corrected $p$ \\
\midrule
\multicolumn{6}{l}{\emph{Base models}} \\
""" + "\n".join(part["base"]) + r"""
\midrule
\multicolumn{6}{l}{\emph{Instruction-tuned models}} \\
""" + "\n".join(part["tuned"]) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
(OUT / "tab_plain.tex").write_text(tex, encoding="utf-8")
print(tex)

# fourth table: base models on the PEERS words (peers_lm_scores.py, e1_errors_vectors.py, e1_lm_models.py)
import csv  # noqa: E402
ER = {(r["model"], r["score"]): r for r in csv.DictReader(open(RES / "e1_errors" / "errors.csv", encoding="utf-8"))}
VE = json.loads((RES / "e1_errors" / "e1_errors_vectors.json").read_text())["ranked_higher"]
LM = json.loads((RES / "e1_lm_models" / "e1_lm_models.json").read_text())


def pc(m, lo, hi):
    return f"{100 * float(m):.0f} [{100 * float(lo):.0f}, {100 * float(hi):.0f}]"


def sg(x):
    return f"${x:.2f}$"


rows = []
for key, name in (("qwen3-4b-base", "Qwen3 4B Base"), ("qwen3-8b-base", "Qwen3 8B Base"), ("gemma-3-12b-pt", "Gemma~3 12B (base)")):
    e = [ER[key, s] for s in ("lp_list", "lp_none", "pull")]
    g, d = LM[key]["pmi_gap_within_person"], LM[key]["matched_predictable"]
    rows.append(" & ".join([name, *(pc(x["said_word_ranked_higher"], x["low"], x["high"]) for x in e),
                            f"{sg(g['gap'])} [{sg(g['ci95_people'][0])}, {sg(g['ci95_people'][1])}]", pc(d["diff"], *d["ci95_people"])]) + r" \\")
for key, name in (("vectors_mean", "GloVe, mean of the list"), ("vectors_closest", "GloVe, closest list word")):
    rows.append(f"{name} & {pc(VE[key]['mean'], *VE[key]['ci95_people'])} & & & & " + r"\\")
tex = r"""\begin{table}[h]
\centering
\caption{Language models on the PEERS words. \emph{Everyday errors} (Study~1): how often, in percent, the word a person
said by mistake scores higher than a word the person did not say, when the model reads the list, when it reads no list,
and for the difference of the two scores; guessing gives 50. \emph{Equal predictability} (Study~3): how much more predictable
spoken errors were than the same person's other new test words (in log-probability; negative: less predictable), and the extra
share of spoken errors called ``old'' against equally predictable words, in percentage points. Brackets: 95\% bootstrap
intervals over people. Figure~\ref{fig:written}c shows a separate run of Qwen3 4B Base, which gives 36 [31, 42].}
\label{tab:peerslm}
\small
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
 & \multicolumn{3}{c}{everyday errors (Study~1)} & \multicolumn{2}{c}{equal predictability (Study~3)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}
score & list & no list & difference & predictability gap & points ``old'' \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
(OUT / "tab_peers_lm.tex").write_text(tex, encoding="utf-8")
print(tex)

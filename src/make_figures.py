"""Figures for paper 2: teaser, Study 1 (pull), Study 2 (written in), Study 3 (brain).

Run: python src/make_figures.py
Reads only saved results:
  results/h8b/h8b_summary.json, h8b_semantic.json                    (Study 1: 7 LMs x 55 DRM lists)
  data/drm55/55 DRM list-Supplementary Material-08-16-24.xlsx        (human norms, Chang et al. 2025; not included)
  results/e1/                                                        (Study 2: PEERS behaviour)
  results/e1_lm_control/e1_lm_control.json                           (Study 2: LM-predictability control)
  results/e2/e2_summary.json                                         (Study 3: pre-speech EEG)
Writes results/figures/fig_*.pdf (+ .png previews) and results/figures/numbers.json with every plotted value.
Illustrations (word constellation, EEG traces, the 'sleep' example) are schematic and say so in the captions.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs  # noqa: E402
import figkit as fk  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

EXP = ROOT / "results"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
fs.setup(6.6)
numbers = {}
W = 5.5

MODELS = [("gemma-3-1b-it", "Gemma 3 1B"), ("qwen3-1.7b", "Qwen3 1.7B"), ("gemma-3-4b-it", "Gemma 3 4B"),
          ("olmo-3-7b-it", "OLMo 3 7B"), ("qwen3-8b", "Qwen3 8B"), ("llama-3.1-8b-it", "Llama 3.1 8B"),
          ("gemma-3-12b-it", "Gemma 3 12B")]
S = json.loads((EXP / "h8b" / "h8b_summary.json").read_text())
SEM = json.loads((EXP / "h8b" / "h8b_semantic.json").read_text())
NORMS = pd.read_excel(ROOT / "data" / "drm55" / "55 DRM list-Supplementary Material-08-16-24.xlsx", sheet_name="data")
NORMS["lure"] = NORMS["list"].str.strip()
NORMS = NORMS.set_index("lure")
E1 = json.loads((EXP / "e1" / "e1_summary.json").read_text())
LMC = json.loads((EXP / "e1_lm_control" / "e1_lm_control.json").read_text())
E2 = json.loads((EXP / "e2" / "e2_summary.json").read_text())
DARK = {fs.BLUE: "#2f58a8", fs.ORANGE: "#a65f0f", fs.VIOLET: "#5b3fa8", fs.TEAL: fs.TEAL_D}


def m(key):
    return S["model"][key + " (results)"]


def sem(key):
    return SEM["model"][key + " (results)"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=260)
    plt.close(fig)


# =====================================================================================================================
# Figure 1: teaser
fig = plt.figure(figsize=(W, 2.78))
C = fk.Canvas(fig)
H = C.h
PW, PY, PH = 176, 34, H - 38
PX = [4, 187, 370]
THEME = [(fs.BLUE, fs.BLUE_T, "1", "Pulled in", "the meaning of a list activates\na word that was never shown"),
         (fs.VIOLET, fs.VIOLET_T, "2", "Said aloud", "the error is spoken; the brain state\njust before hints at what comes next"),
         (fs.ORANGE, fs.ORANGE_T, "3", "Written in", "minutes later, the spoken error\nfeels like a studied word")]
for x, (col, tint, n, t, sub) in zip(PX, THEME):
    C.box(x, PY, PW, PH, fc=fs.PANEL, r=9, z=0)
    C.ax.add_patch(plt.Circle((x + 17, H - 22), 8.5, fc=col, ec="none", zorder=3))
    C.text(x + 17, H - 22.3, n, size=7.6, color="white", ha="center", weight="medium")
    C.text(x + 31, H - 22, t, size=10.5, color=DARK[col], weight="medium")
    C.text(x + 10, H - 44, sub, size=5.9, color=fs.TEXT2, va="center", linespacing=1.2)
for x in (PX[1] - 6, PX[2] - 6):
    C.text(x + 0.5, PY + PH / 2, "›", size=20, color=fs.ARROW, ha="center", va="center")

# panel 1: the pull of a list
cx, cy = PX[0] + PW / 2, 142
words = ["bed", "rest", "awake", "tired", "dream", "snooze", "blanket", "doze", "slumber", "yawn"]
for i, wd in enumerate(words):
    a = np.pi / 2 + 2 * np.pi * i / len(words)
    x, y = cx + 64 * np.cos(a), cy + 43 * np.sin(a)
    C.chip(x, y, wd, fc="white", tc=fs.TEXT, size=6.0, pad=0.28, ec="#e1ddd4")
    dx, dy = cx - x, cy - y
    d = np.hypot(dx, dy)
    C.arrow(x + dx / d * 15, y + dy / d * 9, cx - dx / d * 21, cy - dy / d * 11, color=fs.BLUE_L, lw=0.7, ms=4.5)
C.box(cx - 19, cy - 9, 38, 18, fc=fs.PINK_T, ec=fs.PINK, r=5, lw=0.9, ls=(0, (2.2, 1.4)), z=6)
C.text(cx, cy + 0.5, "sleep", size=7.6, color="#a93c64", ha="center", weight="medium", z=7)
C.lm(PX[0] + 22, 62, 22)
C.text(PX[0] + 38, 66, "a language model reads the list:", size=5.6, color=fs.TEXT2)
C.rich(PX[0] + 38, 55, [("how strongly does it ", None), ("predict “sleep”", {"hl": fs.BLUE_T})], size=5.9)
C.chip(PX[0] + PW / 2, 42, "Study 1 · 7 language models · 55 classic lists", fc=fs.BLUE_T, tc=DARK[fs.BLUE],
       size=5.5, pad=0.32)

# panel 2: the moment of speaking
x0 = PX[1]
C.person(x0 + 24, 176, 30, fc=fs.VIOLET, bg=fs.VIOLET_T)
C.bubble(x0 + 46, 164, 120, 26, fc="white", ec="#d6d2c9", tail=(x0 + 40, 172, "left"), r=6)
C.rich(x0 + 54, 173.5, [("“… dream, bed, ", None), ("sleep", {"hl": fs.PINK_T, "color": "#a93c64",
                                                                 "weight": "medium"}), (" …”", None)], size=6.6)
C.head(x0 + 30, 113, 20, dots=fs.VIOLET_L, hl=(0, 2, 3, 5, 8, 11))
tx, ty, tw = x0 + 60, 114, 108
C.box(tx + tw * 0.56, ty - 22, tw * 0.3, 44, fc=fs.VIOLET_T, r=3, z=2)
for k, (off, sd) in enumerate([(12, 3), (0, 5), (-12, 7)]):
    C.wave(tx, ty + off, tw * 0.86, 9, seed=sd, color=fs.VIOLET if k == 1 else fs.VIOLET_L, lw=0.6, z=4)
C.ax.plot([tx + tw * 0.86] * 2, [ty - 24, ty + 24], color=fs.TEXT, lw=0.8, zorder=5)
C.text(tx + tw * 0.86 + 3, ty + 20, "speech\nonset", size=5.0, color=fs.TEXT2, va="top", linespacing=1.05)
C.text(tx + tw * 0.71, ty - 29, "0.5 s", size=5.4, color=DARK[fs.VIOLET], ha="center")
C.rich(x0 + 12, 72, [("lower ", None), ("theta", {"hl": fs.VIOLET_T, "color": DARK[fs.VIOLET]}),
                     (" before an error →", None)], size=5.9)
C.text(x0 + 12, 61, "the error is more likely to come back", size=5.9)
C.chip(x0 + PW / 2, 42, "Study 3 · scalp EEG · 219 people", fc=fs.VIOLET_T, tc=DARK[fs.VIOLET], size=5.5, pad=0.32)

# panel 3: the recognition test
x0 = PX[2]
C.box(x0 + 12, 138, PW - 24, 52, fc="white", ec=fs.PANEL_EDGE, r=6, z=2)
C.text(x0 + 20, 180, "recognition test", size=5.6, color=fs.TEXT2)
C.text(x0 + 20, 160, "sleep", size=10, weight="medium")
for j, (lab, on) in enumerate([("new", False), ("old", True)]):
    bx = x0 + 92 + j * 36
    C.box(bx, 150, 30, 18, fc=fs.ORANGE if on else "white", ec=fs.ORANGE if on else fs.PANEL_EDGE, r=5, z=3)
    C.text(bx + 15, 159, lab, size=6.4, color="white" if on else fs.TEXT2, ha="center", z=4,
           weight="medium" if on else "normal")
fa_s, fa_n = E1["fa_spoken"], E1["fa_not_spoken"]
numbers["teaser_called_old"] = {"spoken": fa_s, "not_spoken": fa_n}
bx0, bw = x0 + 98, 66
for j, (lab, v, col) in enumerate([("said aloud\nearlier as an error", fa_s, fs.ORANGE),
                                   ("other new words", fa_n, fs.GREY)]):
    y = 112 - j * 26
    C.text(x0 + 12, y, lab, size=5.9, va="center", linespacing=1.1)
    C.box(bx0, y - 7, bw, 14, fc="white", ec="none", r=3, z=2)
    C.box(bx0, y - 7, bw * v, 14, fc=col, r=3, z=3)
    C.text(bx0 + bw * v + 3 if v < 0.5 else bx0 + bw * v - 3, y, f"{v * 100:.0f}%", size=6.4,
           color=fs.TEXT if v < 0.5 else "white", ha="left" if v < 0.5 else "right", weight="medium", z=4)
C.text(bx0 + bw / 2, 128, "called “old”", size=5.6, color=fs.TEXT2, ha="center")
C.chip(x0 + PW / 2, 42, "Study 2 · 236 people · 3,632 sessions", fc=fs.ORANGE_T, tc=DARK[fs.ORANGE], size=5.5,
       pad=0.32)

# timeline
C.ax.plot([14, W * 100 - 14], [17, 17], color=fs.ARROW, lw=0.9, zorder=1)
C.arrow(W * 100 - 24, 17, W * 100 - 10, 17, color=fs.ARROW, lw=0.9, ms=6)
for x, lab in zip(PX, ["study a list", "recall it aloud", "test, minutes later"]):
    C.ax.add_patch(plt.Circle((x + PW / 2, 17), 3.2, fc="white", ec=fs.GREY, lw=0.9, zorder=3))
    C.text(x + PW / 2 + 7, 17, lab, size=5.8, color=fs.TEXT2, va="center", z=4,
           bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
save(fig, "fig_teaser")

# =====================================================================================================================
# Figure 2: Study 1
fig = plt.figure(figsize=(W, 3.45))
C = fk.Canvas(fig)
H = C.h
TOP = 112
C.box(4, H - TOP, W * 100 - 8, TOP - 4, fc=fs.PANEL, r=9, z=0)
C.title(14, H - 20, "a", "Measuring the pull of a list with a language model")
# prompt card
y0 = H - TOP + 14
C.doc(14, y0, 128, 64, fold=10)
C.text(22, y0 + 52, "Recall word list 7:", size=6.0, weight="medium")
C.wrap(22, y0 + 39, [("bed, rest, awake, tired, dream, wake, snooze, blanket, doze, slumber, snore, nap, peace, "
                      "yawn, drowsy,", None), (" ___", {"color": fs.PINK, "weight": "medium"})], 112, size=5.6)
C.arrow(146, y0 + 32, 166, y0 + 32, lw=1.0)
C.box(170, y0 + 8, 54, 50, fc="white", ec=fs.PANEL_EDGE, r=7, z=2)
C.lm(197, y0 + 39, 24)
C.text(197, y0 + 16, "7 open LMs", size=5.6, ha="center")
C.arrow(228, y0 + 32, 246, y0 + 32, lw=1.0)
# next-word bars over the 55 lures (illustration)
lures = ["sleep", "chair", "doctor", "music", "smoke"]
hts = [1.0, 0.36, 0.30, 0.26, 0.21]
bx = 250
for i, (lw_, h) in enumerate(zip(lures, hts)):
    col = fs.BLUE if i == 0 else fs.BLUE_L
    C.box(bx + i * 23, y0 + 18, 14, 40 * h, fc=col, r=2, z=3)
    C.text(bx + i * 23 + 7, y0 + 13, lw_, size=4.8, color=fs.TEXT2 if i else DARK[fs.BLUE], ha="center", va="top",
           rotation=0)
C.text(bx + 5 * 23, y0 + 22, "…", size=7, color=fs.TEXT2)
C.text(bx + 58, y0 + 66, "probability of each list’s lure as the next word", size=5.4, color=fs.TEXT2, ha="center")
C.arrow(378, y0 + 32, 394, y0 + 32, lw=1.0)
C.box(398, y0 + 14, 144, 40, fc="white", ec=fs.BLUE_L, r=7, z=2)
C.text(470, y0 + 44, "lure pull", size=6.6, ha="center", weight="medium", color=DARK[fs.BLUE])
C.text(470, y0 + 30, "log p(own lure) − mean log p(other lures)", size=5.5, ha="center")
C.text(470, y0 + 20, "averaged over 30 list labels", size=5.0, ha="center", color=fs.TEXT2)
C.text(470, y0 + 4, "then compared with human false recall", size=5.4, ha="center",
       color=fs.TEXT2)

# b: radar of correlations across models
BY = 8
BH = H - TOP - 12
PXS = [(4, 176), (186, 190), (382, 164)]
for x, w in PXS:
    C.box(x, BY - 4, w, BH, fc=fs.PANEL, r=9, z=0)
C.title(14, BY + BH - 22, "b", "Seven models agree")
C.title(196, BY + BH - 22, "c", "Lure pull tracks false recall")
C.title(392, BY + BH - 22, "d", "What it adds to the norms")
rr = {"recall": [m(k)["P_false_recall"]["spearman"] for k, _ in MODELS],
      "recognition": [m(k)["S1_false_recognition"]["spearman"] for k, _ in MODELS]}
mbas = m(MODELS[0][0])["ref_MBAS_false_recall"]["spearman"]
numbers["study1_spearman"] = {**rr, "models": [n for _, n in MODELS], "MBAS_false_recall": mbas}
ra = C.axes_at(40, BY + 18, 104, 104, projection="polar")
ang = np.linspace(0, 2 * np.pi, len(MODELS), endpoint=False)
ra.set_theta_offset(np.pi / 2)
ra.set_theta_direction(-1)
ra.set_ylim(0, 0.8)
ra.set_yticks([0.2, 0.4, 0.6, 0.8])
ra.set_yticklabels(["", ".4", "", ".8"], fontsize=4.8, color=fs.TEXT2)
ra.set_rlabel_position(360 / 14)
ra.set_xticks(ang)
ra.set_xticklabels([n.replace(" ", "\n", 1) for _, n in MODELS], fontsize=5.2, linespacing=1.0)
ra.tick_params(axis="x", pad=0)
ra.grid(color=fs.GRID, lw=0.6)
ra.spines["polar"].set_color(fs.PANEL_EDGE)
ra.set_facecolor("white")
A = list(ang) + [ang[0]]
ra.plot(np.linspace(0, 2 * np.pi, 200), [mbas] * 200, color=fs.TEXT2, lw=0.8, ls=(0, (2, 1.5)))
for key, col, mk in (("recognition", fs.ORANGE, "s"), ("recall", fs.BLUE, "o")):
    v = rr[key] + [rr[key][0]]
    ra.fill(A, v, color=col, alpha=0.14, lw=0)
    ra.plot(A, v, color=col, lw=1.3, marker=mk, ms=2.6)
for i, (lab, col, mk, ls) in enumerate([("false recall", fs.BLUE, "o", "-"), ("false recognition", fs.ORANGE, "s", "-"),
                                        ("association norms alone", fs.TEXT2, None, (0, (2, 1.5)))]):
    xx0 = 14 + (i % 2) * 78
    yy = BY + BH - 48 - (i // 2) * 10
    C.ax.plot([xx0, xx0 + 12], [yy, yy], color=col, lw=1.2 if mk else 0.8, ls=ls, zorder=6)
    if mk:
        C.ax.plot([xx0 + 6], [yy], marker=mk, color=col, ms=2.4, zorder=7)
    C.text(xx0 + 16, yy, lab, size=5.4)
C.text(14, BY + BH - 36, "Spearman ρ with human data, 55 lists", size=5.4, color=fs.TEXT2)

# c: scatter with marginals (Gemma 3 4B)
sc = m("gemma-3-4b-it")["score_by_list"]
lists = sorted(sc)
x = np.array([sc[k] for k in lists])
y = np.array([float(NORMS.loc[k, "FalseRecall"]) for k in lists])
mb = np.array([float(NORMS.loc[k, "MBAS"]) for k in lists])
numbers["study1_scatter"] = {"lists": lists, "pull": x.tolist(), "false_recall": y.tolist(), "MBAS": mb.tolist()}
cm = LinearSegmentedColormap.from_list("b", ["#dce6fa", "#4a78cf", "#1d3f86"])
ax = C.axes_at(224, BY + 50, 110, 80)
axt = C.axes_at(224, BY + 132, 110, 14)
axr = C.axes_at(336, BY + 50, 14, 80)
s = ax.scatter(x, y, c=mb, cmap=cm, s=13, edgecolors="white", linewidths=0.4, zorder=3)
k = np.polyfit(x, y, 1)
xx = np.linspace(x.min(), x.max(), 10)
ax.plot(xx, np.polyval(k, xx), color=fs.BLUE, lw=0.9, alpha=0.8, zorder=2)
for lab in ("sleep", "doctor"):
    i = lists.index(lab)
    ax.annotate(lab, (x[i], y[i]), xytext=(-4, -1), textcoords="offset points", fontsize=5.2, ha="right",
                va="center", color=fs.TEXT)
axt.hist(x, bins=14, color=fs.BLUE_L, ec="white", lw=0.4)
axr.hist(y, bins=12, orientation="horizontal", color=fs.BLUE_L, ec="white", lw=0.4)
for a_ in (axt, axr):
    a_.axis("off")
axt.set_xlim(ax.get_xlim())
axr.set_ylim(ax.get_ylim())
ax.set_xlabel("lure pull, Gemma 3 4B", labelpad=1.5)
ax.set_ylabel("false recall", labelpad=1.5)
fs.clean(ax, grid="both")
rho = m("gemma-3-4b-it")["P_false_recall"]["spearman"]
ax.text(0.97, 0.04, f"ρ = {rho:.2f}", transform=ax.transAxes, fontsize=5.8, va="bottom", ha="right")
cax = C.axes_at(208, BY + 5, 50, 4)
cb = fig.colorbar(s, cax=cax, orientation="horizontal")
cb.outline.set_visible(False)
cb.set_ticks([])
C.text(262, BY + 7, "colour: backward association", size=5.0, color=fs.TEXT2)

# d: R^2 from association norms alone and with lure pull
ad = C.axes_at(440, BY + 30, 94, 112)
r2b = [m(k)["S2_beyond_MBAS"]["r2_MBAS"] for k, _ in MODELS]
r2m = [m(k)["S2_beyond_MBAS"]["r2_MBAS_plus_model"] for k, _ in MODELS]
gci = [m(k)["S2_beyond_MBAS"]["r2_gain_ci95"] for k, _ in MODELS]
numbers["study1_r2"] = {"models": [n for _, n in MODELS], "r2_MBAS": r2b, "r2_MBAS_plus_pull": r2m,
                        "gain_ci95": gci}
yy = np.arange(len(MODELS))[::-1]
for yv, b0, b1 in zip(yy, r2b, r2m):
    ad.barh(yv, b0, color=fs.GREY_L, height=0.62, zorder=2)
    ad.barh(yv, b1 - b0, left=b0, color=fs.BLUE, height=0.62, zorder=3)
ad.set_yticks(yy)
ad.set_yticklabels([n for _, n in MODELS], fontsize=5.4)
ad.tick_params(axis="y", length=0)
ad.set_xlim(0.3, 0.65)
ad.set_xticks([0.3, 0.4, 0.5, 0.6])
ad.set_xticklabels([".3", ".4", ".5", ".6"])
ad.set_xlabel("variance explained (R²)", labelpad=1.5)
fs.clean(ad, grid="x")
ad.spines["left"].set_visible(False)
for i, (lab, col) in enumerate([("norms alone", fs.GREY_L), ("+ lure pull", fs.BLUE)]):
    C.ax.add_patch(plt.Rectangle((394 + i * 64, BY + BH - 44), 8, 6, fc=col, ec="none", zorder=6))
    C.text(405 + i * 64, BY + BH - 41, lab, size=5.4)
save(fig, "fig_pull")

# =====================================================================================================================
# Figure 3: Study 2
L = pd.read_csv(EXP / "e1" / "e1_lures.csv.gz")
L = L.dropna(subset=["old", "sim_max", "sim_top5", "log_rank"]).copy()
assert len(L) == E1["n_lures"] and int(L.spoken.sum()) == E1["n_spoken_lures"]
L = L.dropna(subset=["conf"])
L["oldness"] = np.where(L.old == 1, L.conf, -L.conf).astype(int)
levels = [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]
dist = {g: [float((L[L.spoken == g].oldness == v).mean()) for v in levels] for g in (1, 0)}
numbers["study2_dist"] = {"levels": levels, "spoken": dist[1], "not_spoken": dist[0]}
fig = plt.figure(figsize=(W, 2.2))
C = fk.Canvas(fig)
H = C.h
PXS = [(4, 232), (242, 150), (398, 148)]
for x, w in PXS:
    C.box(x, 4, w, H - 8, fc=fs.PANEL, r=9, z=0)
C.title(14, H - 22, "a", "Spoken errors feel studied")
C.title(252, H - 22, "b", "Halfway to studied")
C.title(408, H - 22, "c", "Matched comparisons")
# a: diverging confidence bars
newc = ["#1d3f86", "#3a62b8", "#6f92d8", "#a9c0ee", "#d8e3f8"]
oldc = ["#fbe6cc", "#f5c88f", "#e9a050", "#d07e1e", "#9a5810"]
cols = newc + oldc
aa = C.axes_at(86, 64, 142, 108)
rows = [(1, "said aloud earlier\nas an error"), (0, "other new words")]
for r, (g, lab) in enumerate(rows):
    yv = 1 - r
    d = dist[g]
    left = -sum(d[:5])
    for v, c in zip(d, cols):
        aa.barh(yv, v, left=left, color=c, height=0.5, ec="white", lw=0.5, zorder=3)
        left += v
    aa.text(sum(d[5:]) + 0.04, yv, f"{sum(d[5:]) * 100:.0f}%", fontsize=6.4, va="center", ha="left",
            color=DARK[fs.ORANGE] if g else fs.TEXT2, weight="medium" if g else "normal")
aa.axvline(0, color=fs.TEXT, lw=0.7, zorder=4)
aa.set_yticks([1, 0])
aa.set_yticklabels([lab for _, lab in rows], fontsize=5.9, linespacing=1.1)
aa.tick_params(axis="y", length=0)
aa.set_xlim(-1.0, 1.0)
aa.set_xticks([-1, -0.5, 0, 0.5, 1])
aa.set_xticklabels(["100%", "50%", "0", "50%", "100%"])
aa.set_ylim(-0.55, 1.55)
fs.clean(aa, grid="x")
aa.spines["left"].set_visible(False)
aa.text(-0.04, 1.42, "← “new”", fontsize=5.8, ha="right", va="center", color=DARK[fs.BLUE])
aa.text(0.04, 1.42, "“old” →", fontsize=5.8, ha="left", va="center", color=DARK[fs.ORANGE])
# confidence key
kx, ky = 20, 26
C.text(kx, ky, "confidence", size=5.4, color=fs.TEXT2)
for i, c in enumerate(cols):
    C.ax.add_patch(plt.Rectangle((kx + 46 + i * 15, ky - 4), 14, 8, fc=c, ec="white", lw=0.5, zorder=4))
C.text(kx + 46, ky - 11, "sure new", size=5.0, color=fs.TEXT2)
C.text(kx + 46 + 150, ky - 11, "sure old", size=5.0, color=fs.TEXT2, ha="right")
# b: ladder of P(old)
T = E1["targets"]
lad = [("other new words", fa_n, fs.GREY), ("new, but said aloud", fa_s, fs.ORANGE),
       ("studied, never recalled", T["hit_never_recalled"], fs.BLUE_L), ("studied and recalled",
                                                                          T["hit_recalled_only"], fs.BLUE)]
numbers["study2_ladder"] = {k: v for k, v, _ in lad}
ab = C.axes_at(252, 38, 132, 124)
for i, (lab, v, col) in enumerate(lad):
    ab.plot([0, v], [i, i], color=col, lw=2.4, solid_capstyle="round", zorder=2, alpha=0.55)
    ab.plot(v, i, "o", color=col, ms=6.2 if col == fs.ORANGE else 4.8, mec="white", mew=0.6, zorder=3)
    ab.text(0.0, i + 0.33, lab, fontsize=5.8, va="bottom", color=DARK.get(col, fs.TEXT) if col != fs.GREY
            else fs.TEXT2, weight="medium" if col == fs.ORANGE else "normal")
ab.set_ylim(-0.5, 3.9)
ab.set_yticks([])
ab.set_xlim(0, 1.02)
ab.set_xticks([0, 0.5, 1])
ab.set_xticklabels(["0", ".5", "1"])
ab.set_xlabel("share called “old”", labelpad=1.5)
fs.clean(ab, grid="x")
ab.spines["left"].set_visible(False)
# c: matched comparisons
rows = [("equally related\nnew words", E1["matched_3nn"]["fa_diff"], E1["matched_3nn"]["ci95_fa_diff"]),
        ("the same word,\nunspoken by others", E1["within_word"]["mean_diff"], E1["within_word"]["ci95"]),
        ("equally predictable\nfor an LM", LMC["matched_3nn_pmi"]["fa_diff"], LMC["matched_3nn_pmi"]["ci95"])]
numbers["study2_effects"] = {r[0].replace("\n", " "): [r[1]] + list(r[2]) for r in rows}
ac = C.axes_at(474, 38, 66, 124)
yv = np.arange(len(rows))[::-1]
for yy_, (lab, v, ci) in zip(yv, rows):
    ac.barh(yy_, v, color=fs.ORANGE_T, height=0.5, zorder=2)
    ac.plot(ci, [yy_, yy_], color=DARK[fs.ORANGE], lw=1.2, solid_capstyle="round", zorder=3)
    ac.plot(v, yy_, "o", color=fs.ORANGE, ms=4.0, zorder=4, mec="white", mew=0.5)
ac.set_yticks(yv)
ac.set_yticklabels([r[0] for r in rows], fontsize=5.4, linespacing=1.05)
ac.tick_params(axis="y", length=0)
ac.set_xlim(0, 0.45)
ac.set_xticks([0, 0.2, 0.4])
ac.set_xticklabels(["0", ".2", ".4"])
ac.set_xlabel("extra share “old”", labelpad=1.5)
ac.set_ylim(-0.6, 2.6)
fs.clean(ac, grid="x")
ac.spines["left"].set_visible(False)
save(fig, "fig_written")

# =====================================================================================================================
# Figure 4: Study 3
fig = plt.figure(figsize=(W, 2.75))
C = fk.Canvas(fig)
H = C.h
TOP = 92
C.box(4, H - TOP, W * 100 - 8, TOP - 4, fc=fs.PANEL, r=9, z=0)
C.title(14, H - 20, "a", "Reading the brain in the half-second before a word is spoken")
y0 = H - TOP + 10
C.head(36, y0 + 28, 18, dots=fs.VIOLET_L)
C.arrow(60, y0 + 28, 76, y0 + 28, lw=1.0)
tx, tw = 80, 130
C.box(tx + tw * 0.58, y0 + 4, tw * 0.28, 52, fc=fs.VIOLET_T, r=3, z=2)
for k, (off, sd) in enumerate([(14, 11), (0, 12), (-14, 13)]):
    C.wave(tx, y0 + 30 + off, tw * 0.86, 10, seed=sd, color=fs.VIOLET if k == 1 else fs.VIOLET_L, lw=0.6, z=4)
C.ax.plot([tx + tw * 0.86] * 2, [y0 + 2, y0 + 58], color=fs.TEXT, lw=0.8, zorder=5)
C.text(tx + tw * 0.86 + 3, y0 + 54, "speech\nonset", size=5.0, color=fs.TEXT2, va="top", linespacing=1.05)
C.text(tx + tw * 0.72, y0 - 3, "500 ms", size=5.4, color=DARK[fs.VIOLET], ha="center")
C.arrow(232, y0 + 28, 250, y0 + 28, lw=1.0)
rng = np.random.default_rng(4)
shade = [fs.VIOLET_T, fs.VIOLET_L, "#a58ddd", fs.VIOLET]
gx = 256
for i in range(10):
    for j in range(5):
        c = shade[int(rng.integers(0, 4))]
        C.ax.add_patch(plt.Rectangle((gx + i * 7.2, y0 + 12 + j * 7.2), 6.4, 6.4, fc=c, ec="none", zorder=3))
C.text(gx + 36, y0 + 4, "power: 10 frequencies × channels", size=5.2, color=fs.TEXT2, ha="center")
C.text(gx - 5, y0 + 30, "channels", size=4.8, color=fs.TEXT2, ha="right", rotation=90, va="center")
C.arrow(332, y0 + 42, 352, y0 + 50, lw=1.0)
C.arrow(332, y0 + 18, 352, y0 + 10, lw=1.0)
C.box(356, y0 + 36, 184, 26, fc="white", ec=fs.PANEL_EDGE, r=6, z=2)
C.rich(364, y0 + 46, [("decoder:", {"weight": "medium"}), (" correct recall or ", None),
                      ("error", {"hl": fs.PINK_T})], size=6.0)
C.box(356, y0 - 2, 184, 26, fc="white", ec=fs.PANEL_EDGE, r=6, z=2)
C.rich(364, y0 + 8, [("theta", {"hl": fs.VIOLET_T}), (" and ", None), ("high-frequency", {"hl": fs.BLUE_T}),
                     (" power: said again?", None)], size=6.0)
# lower panels
BY, BH = 4, H - TOP - 10
PXS = [(4, 188), (198, 172), (376, 170)]
for x, w in PXS:
    C.box(x, BY, w, BH, fc=fs.PANEL, r=9, z=0)
C.title(14, BY + BH - 20, "b", "Errors are decodable")
C.title(208, BY + BH - 20, "c", "Quieter before an error")
C.title(386, BY + BH - 20, "d", "Lower theta, more repeats")
auc = np.sort(np.array(list(E2["E4_auc_by_participant"].values()), dtype=float))
e4 = E2["E4_correct_vs_intrusion"]
assert len(auc) == e4["n_participants"]
numbers["study3_auc"] = {"n": int(len(auc)), "mean": float(auc.mean()), "ci95": e4["ci95_mean"],
                         "share_above_half": float((auc > 0.5).mean())}
ab = C.axes_at(36, BY + 30, 148, 94)
xs = np.arange(len(auc))
ab.bar(xs, auc - 0.5, bottom=0.5, width=1.0, color=[fs.VIOLET if v > 0.5 else fs.GREY_L for v in auc], lw=0,
       zorder=2)
ab.axhspan(0.57, 0.59, color=fs.ORANGE_T, zorder=1)
ab.axhline(0.5, color=fs.TEXT, lw=0.7, zorder=3)
ab.axhline(auc.mean(), color=DARK[fs.VIOLET], lw=0.8, ls=(0, (2, 1.5)), zorder=4)
ab.text(4, auc.mean() + 0.008, "mean", fontsize=5.3, color=DARK[fs.VIOLET], va="bottom")
ab.text(4, 0.565, "earlier study", fontsize=5.0, color=DARK[fs.ORANGE], va="top")
ab.set_xlim(-1, len(auc))
ab.set_ylim(0.38, 0.84)
ab.set_xticks([])
ab.set_xlabel("219 people, sorted", labelpad=2)
ab.set_ylabel("AUC", labelpad=1.5)
fs.clean(ab, grid="y")
# c: mean power by outcome
pw = {"theta": E2["E2_restorage"]["mean_theta"], "high-frequency": E2["E2_restorage"]["mean_hfa"]}
numbers["study3_power"] = pw
ac = C.axes_at(240, BY + 30, 122, 94)
groups = [("correct", "correct\nrecall", fs.TEAL), ("pli", "earlier-list\nerror", fs.BLUE),
          ("eli", "new-word\nerror", fs.ORANGE)]
for gi, (feat, vals) in enumerate(pw.items()):
    for j, (k, lab, col) in enumerate(groups):
        xv = gi * 3.6 + j
        ac.bar(xv, vals[k], width=0.78, color=col, zorder=3)
    ac.text(gi * 3.6 + 1, 0.022, feat, ha="center", fontsize=5.8, color=fs.TEXT)
ac.axhline(0, color=fs.TEXT, lw=0.7, zorder=4)
ac.set_xticks([])
ac.set_ylim(-0.1, 0.035)
ac.set_ylabel("pre-speech power (z)", labelpad=1.5)
fs.clean(ac, grid="y")
for j, (k, lab, col) in enumerate(groups):
    lx_ = [208, 248, 306][j]
    C.ax.add_patch(plt.Rectangle((lx_, BY + 9), 6, 6, fc=col, ec="none", zorder=6))
    C.text(lx_ + 8, BY + 12, ["correct", "earlier-list error", "new-word error"][j], size=4.9)
# d: coefficients
rs = E2["E2_restorage"]["models"]
rows = [("theta", "said again", rs["restored_said"]["theta_coef"], rs["restored_said"]["theta_ci95"], fs.VIOLET),
        ("high-freq.", "said again", rs["restored_said"]["hfa_coef"], rs["restored_said"]["hfa_ci95"], fs.VIOLET),
        ("theta", "called old", rs["lure_old"]["theta_coef"], rs["lure_old"]["theta_ci95"], fs.GREY),
        ("high-freq.", "called old", rs["lure_old"]["hfa_coef"], rs["lure_old"]["hfa_ci95"], fs.GREY)]
numbers["study3_coefs"] = {f"{r[0]} / {r[1]}": [r[2]] + list(r[3]) for r in rows}
ad = C.axes_at(444, BY + 32, 96, 92)
yv = [3.2, 2.2, 0.9, -0.1]
for y_, (feat, out, v, ci, col) in zip(yv, rows):
    ad.plot(ci, [y_, y_], color=col, lw=1.3, solid_capstyle="round", zorder=3)
    ad.plot(v, y_, "o", color=col, ms=4.2, mec="white", mew=0.5, zorder=4)
ad.axvline(0, color=fs.TEXT, lw=0.7, zorder=2)
ad.set_yticks(yv)
ad.set_yticklabels([r[0] for r in rows], fontsize=5.5)
ad.tick_params(axis="y", length=0)
ad.text(-0.72, 3.72, "said again later", fontsize=5.6, color=DARK[fs.VIOLET], weight="medium",
        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"), zorder=5)
ad.text(-0.72, 1.42, "called “old” at test", fontsize=5.6, color=fs.TEXT2,
        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"), zorder=5)
ad.set_xlim(-0.75, 0.7)
ad.set_ylim(-0.7, 4.1)
ad.set_xlabel("effect (log-odds per SD)", labelpad=1.5)
fs.clean(ad, grid="x")
ad.spines["left"].set_visible(False)
save(fig, "fig_brain")

(OUT / "numbers.json").write_text(json.dumps(numbers, indent=1))
print("ok")

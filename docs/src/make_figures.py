"""Draws the README figures (docs/figures/*.png) from the logged runs in parts/results_*.json.

usage (from the repo root):  python3 docs/src/make_figures.py
Same palette as the report. Solid white backgrounds so the charts read in GitHub's light and dark themes.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from datasets import load_dataset
from sklearn.metrics import f1_score, confusion_matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "docs", "figures"); os.makedirs(OUT, exist_ok=True)

runs = json.load(open(os.path.join(ROOT, "parts", "results_fatima.json")))
runs += json.load(open(os.path.join(ROOT, "parts", "results_emaan.json")))      # contains A1 and A4
ds = load_dataset("dair-ai/emotion", "split")
y = np.array(ds["test"]["label"]); LABELS = ds["test"].features["label"].names
NAME = {r["approach"][:2]: r["approach"] for r in runs}
ORDER = ["A1", "A2", "A3", "A4"]
SHORT = {"A1": "A1  TF-IDF + NB", "A2": "A2  DistilRoBERTa", "A3": "A3  Qwen + LoRA", "A4": "A4  Qwen few-shot"}
get = lambda a, reg="2000", seed=42: next(r for r in runs if r["approach"] == NAME[a] and r["regime"] == reg and r["seed"] == seed)
small = lambda a: np.array([r["test_macro_f1"] for r in runs if r["approach"] == NAME[a] and r["regime"] == "200"])

INK, MUTED, RULE, C2000, C200 = "#1E1530", "#6B6380", "#E2DAF0", "#5E35B1", "#A98BE0"
PURPLES = LinearSegmentedColormap.from_list("p", ["#F4F0FA", "#4A1F8C"])
plt.rcParams.update({"font.family": ["Avenir", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": RULE,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 100})

def finish(fig, name, title, caveat=None):
    fig.suptitle(title, x=0.02, y=1.0, ha="left", va="bottom", fontsize=13, family=["Avenir Next", "DejaVu Sans"], color=INK)
    if caveat: fig.text(0.02, 0.01, caveat, fontsize=8.5, color=MUTED, ha="left", va="bottom")
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig); print("wrote", name)

def clean(ax, grid="x"):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=RULE, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)

# ---------------------------------------------------------------- 1. 2,000 vs 200 labels
f_full = np.array([get(a)["test_macro_f1"] for a in ORDER])
f_small = np.array([small(a).mean() for a in ORDER]); sd = np.array([small(a).std(ddof=1) if len(small(a)) > 1 else 0 for a in ORDER])
fig, ax = plt.subplots(figsize=(8, 4.2))
yy = np.arange(len(ORDER)); h = 0.36
ax.barh(yy - h / 2 - 0.01, f_full, h, color=C2000, label="2,000 training labels")
ax.barh(yy + h / 2 + 0.01, f_small, h, color=C200, label="200 training labels (mean of 3 seeds)")
ax.errorbar(f_small, yy + h / 2 + 0.01, xerr=sd, fmt="none", ecolor=INK, elinewidth=1.1, capsize=3)
for i in range(len(ORDER)):
    ax.text(f_full[i] + 0.01, yy[i] - h / 2, f"{f_full[i]:.3f}", va="center", fontsize=9, fontweight="bold")
    ax.text(f_small[i] + sd[i] + 0.01, yy[i] + h / 2, f"{f_small[i]:.3f}" + (f" ± {sd[i]:.3f}" if sd[i] else ""), va="center", fontsize=9, color=MUTED)
    ax.text(1.0, yy[i] + h / 2, f"keeps {100 * f_small[i] / f_full[i]:.0f}%", va="center", ha="right", fontsize=9, color=MUTED)
ax.set_yticks(yy, [SHORT[a] for a in ORDER]); ax.invert_yaxis(); ax.set_xlim(0, 1.0); ax.set_xlabel("test macro-F1")
clean(ax); ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, frameon=False, fontsize=9.5)
finish(fig, "datasize.png", "Test macro-F1 with 2,000 and with 200 training labels")

# ---------------------------------------------------------------- 2. quality vs size
fig, ax = plt.subplots(figsize=(8, 3.8))
for a in ORDER:
    r = get(a)
    ax.scatter(r["params"], r["test_macro_f1"], s=90, color=C2000 if a == "A2" else C200, edgecolor="white", linewidth=2, zorder=3)
    note = f"{SHORT[a]}\n{r['params']/1e6:.1f}M params, trains in {r['train_min']:.1f} min" if r["params"] > 1e6 else \
           f"{SHORT[a]}\n{r['params']/1e3:.0f}K params, trains in < 1 s"
    if a == "A4": note = f"{SHORT[a]}\n{r['params']/1e6:.1f}M params, no training"
    dy = {"A1": -16, "A2": 8, "A3": -26, "A4": 8}[a]
    ax.annotate(note, (r["params"], r["test_macro_f1"]), xytext=(10, dy), textcoords="offset points", fontsize=8.5, color=INK)
ax.set_xscale("log"); ax.set_xlim(8e4, 4e9); ax.set_ylim(0.45, 0.92)
ax.set_xlabel("parameters (log scale)"); ax.set_ylabel("test macro-F1")
clean(ax, grid="both"); ax.spines["left"].set_visible(True)
finish(fig, "quality_vs_size.png", "Test macro-F1 against model size (2,000 labels)")

# ---------------------------------------------------------------- 3. per-class F1
cols = [(a, reg) for a in ORDER for reg in ("2000", "200")]
M = np.array([f1_score(y, get(a, reg)["test_pred"], average=None, labels=list(range(6))) for a, reg in cols]).T
fig, ax = plt.subplots(figsize=(8, 3.9))
ax.imshow(M, cmap=PURPLES, vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9, color="white" if M[i, j] > .55 else INK)
ax.set_xticks(range(len(cols)), [f"{a}\n{'2,000' if reg == '2000' else '200'}" for a, reg in cols], fontsize=9)
ax.set_yticks(range(6), LABELS); ax.tick_params(length=0)
for x in (1.5, 3.5, 5.5): ax.axvline(x, color="white", lw=4)
for s in ax.spines.values(): s.set_visible(False)
finish(fig, "per_class_f1.png", "Test F1 per emotion, by approach and number of training labels")

# ---------------------------------------------------------------- 4. final model: confusion + reliability
r = get("A2"); pred, proba = np.array(r["test_pred"]), np.array(r["test_proba"])
cm = confusion_matrix(y, pred, labels=list(range(6)), normalize="true")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw=dict(width_ratios=[1.05, 1]))
ax1.imshow(cm, cmap=PURPLES, vmin=0, vmax=1)
for i in range(6):
    for j in range(6):
        ax1.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if cm[i, j] > .55 else INK)
ax1.set_xticks(range(6), LABELS, rotation=40, ha="right", fontsize=8.5); ax1.set_yticks(range(6), LABELS, fontsize=8.5)
ax1.set_xlabel("predicted"); ax1.set_ylabel("true"); ax1.tick_params(length=0)
for s in ax1.spines.values(): s.set_visible(False)
ax1.set_title("Confusion matrix (row-normalised)", fontsize=10, color=MUTED, loc="left")
for a, col in (("A2", C2000), ("A1", C200)):
    pr = np.array(get(a)["test_proba"]); conf, ok = pr.max(1), pr.argmax(1) == y
    b = np.minimum((conf * 10).astype(int), 9)
    pts = [(conf[b == k].mean(), ok[b == k].mean()) for k in range(10) if (b == k).sum() >= 10]
    ax2.plot(*zip(*pts), "-o", color=col, lw=2, ms=6, label=f"{SHORT[a].split('  ')[0]} {SHORT[a].split('  ')[1]}")
ax2.plot([0, 1], [0, 1], "--", color=MUTED, lw=1, label="perfect calibration")
ax2.set_xlim(0.15, 1.02); ax2.set_ylim(0, 1.02); ax2.set_xlabel("confidence"); ax2.set_ylabel("accuracy")
clean(ax2, grid="both"); ax2.spines["left"].set_visible(True); ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
ax2.set_title("Reliability (bins with at least 10 tweets)", fontsize=10, color=MUTED, loc="left")
finish(fig, "final_model.png", "Final model (A2): where it errs, and how far to trust its confidence")

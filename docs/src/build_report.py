"""Builds docs/Report_Priors_vs_Labels.pdf from the logged runs in parts/results_*.json.

usage (from the repo root):  python3 docs/src/build_report.py
Needs: numpy, scikit-learn, datasets (for the test labels), and Google Chrome for the PDF.
Every table and chart is computed from the logged runs; the prose quotes the same numbers.
"""
import html, json, os, subprocess, sys
import numpy as np
from datasets import load_dataset
from sklearn.metrics import f1_score, confusion_matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_HTML = os.path.join(ROOT, "docs", "src", "report.html")
OUT_PDF = os.path.join(ROOT, "docs", "Report_Priors_vs_Labels.pdf")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# ------------------------------------------------------------------ data
runs = json.load(open(os.path.join(ROOT, "parts", "results_fatima.json")))
runs += json.load(open(os.path.join(ROOT, "parts", "results_emaan.json")))      # contains A1 and A4
ds = load_dataset("dair-ai/emotion", "split")
y = np.array(ds["test"]["label"]); LABELS = ds["test"].features["label"].names
NAME = {r["approach"][:2]: r["approach"] for r in runs}
ORDER = ["A1", "A2", "A3", "A4"]
get = lambda a, reg="2000", seed=42: next(r for r in runs if r["approach"] == NAME[a] and r["regime"] == reg and r["seed"] == seed)
small = lambda a: [r["test_macro_f1"] for r in runs if r["approach"] == NAME[a] and r["regime"] == "200"]
mf1 = lambda yt, yp: f1_score(yt, yp, average="macro", labels=list(range(6)), zero_division=0)

def boot_ci(pred, n=1000, seed=42):
    idx = np.random.default_rng(seed).integers(0, len(y), (n, len(y)))
    return np.percentile([mf1(y[i], np.asarray(pred)[i]) for i in idx], [2.5, 97.5])

def ece(proba, n_bins=10):
    conf, ok = proba.max(1), proba.argmax(1) == y
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return sum(abs(ok[b == k].mean() - conf[b == k].mean()) * (b == k).mean() for k in range(n_bins) if (b == k).any())

M = {}
for a in ORDER:
    r = get(a); s = small(a)
    M[a] = dict(params=r["params"], trainable=r["config"].get("trainable_params", r["params"]), train=r["train_min"],
                infer=r["infer_min"], val=r["val_macro_f1"], acc=r["test_acc"], f1=r["test_macro_f1"], ci=boot_ci(r["test_pred"]),
                s_mean=np.mean(s), s_sd=np.std(s, ddof=1) if len(s) > 1 else 0.0, n_seeds=len(s),
                pc2000=f1_score(y, r["test_pred"], average=None, labels=list(range(6))),
                pc200=f1_score(y, get(a, "200")["test_pred"], average=None, labels=list(range(6))))
    M[a]["kept"] = 100 * M[a]["s_mean"] / M[a]["f1"]

# ------------------------------------------------------------------ style
INK, MUTED, RULE, TINT, DEEP, ACC = "#1E1530", "#6B6380", "#E2DAF0", "#F4F0FA", "#24123F", "#5E35B1"
OWN = {"Asma": "#6B3FC0", "Fatima": "#C4428C", "Emaan": "#C98A1B"}
SERIF = "'Iowan Old Style','Palatino',Georgia,serif"
SANS = "'Avenir Next','Helvetica Neue',Arial,sans-serif"
e = html.escape
OWNER = {"A1": "Asma", "A2": "Fatima", "A3": "Fatima", "A4": "Emaan"}
TSHORT = {"A1": "TF-IDF + NB", "A2": "DistilRoBERTa", "A3": "Qwen + LoRA", "A4": "Qwen few-shot"}
SHORT = {"A1": "TF-IDF + Complement NB", "A2": "DistilRoBERTa, fine-tuned", "A3": "Qwen2.5-0.5B + LoRA", "A4": "Qwen2.5-0.5B, frozen, few-shot"}

def text(x, y_, s, size=11, w=400, fill=INK, anchor="start", font=SANS):
    return f'<text x="{x}" y="{y_}" font-family="{font}" font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{anchor}">{e(s)}</text>'

def bar(x0, y0, w, h, col):
    """Horizontal bar, 3px rounded data end, square at the baseline."""
    w = max(w, 3)
    return f'<path d="M{x0},{y0} H{x0+w-3} a3,3 0 0 1 3,3 V{y0+h-3} a3,3 0 0 1 -3,3 H{x0} z" fill="{col}"/>'

# ------------------------------------------------------------------ Figure: 2,000 vs 200 labels
def fig_datasize():
    C2000, C200 = "#5E35B1", "#A98BE0"
    W, x0, top, rowh, bh = 666, 196, 30, 62, 15
    pw = W - x0 - 64; H = top + 4 * rowh + 26
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    for v in (0, .25, .5, .75, 1):
        x = x0 + v * pw
        s += [f'<line x1="{x}" y1="{top-8}" x2="{x}" y2="{H-24}" stroke="{RULE}" stroke-width="{1.2 if v == 0 else .8}"/>',
              text(x, H - 8, ("%.2f" % v).rstrip("0").rstrip(".") if v else "0", 9.5, 400, MUTED, "middle")]
    for i, a in enumerate(ORDER):
        m, y0 = M[a], top + i * rowh
        s += [f'<rect x="0" y="{y0+2}" width="3" height="{2*bh+4}" fill="{OWN[OWNER[a]]}"/>',
              text(12, y0 + 14, a, 12, 600, font=SERIF), text(36, y0 + 14, SHORT[a], 10.5, 500),
              text(12, y0 + 31, f"keeps {m['kept']:.0f}% of its score", 9.5, 400, MUTED)]
        s += [bar(x0, y0, m["f1"] * pw, bh, C2000), text(x0 + m["f1"] * pw + 6, y0 + bh - 3, f"{m['f1']:.3f}", 9.5, 600)]
        y2 = y0 + bh + 3; xm = x0 + m["s_mean"] * pw
        s += [bar(x0, y2, m["s_mean"] * pw, bh, C200)]
        if m["s_sd"]:
            xl, xr = x0 + (m["s_mean"] - m["s_sd"]) * pw, x0 + (m["s_mean"] + m["s_sd"]) * pw
            s.append(f'<path d="M{xl},{y2+bh/2} H{xr} M{xl},{y2+3} V{y2+bh-3} M{xr},{y2+3} V{y2+bh-3}" stroke="{INK}" stroke-width="1.2" fill="none"/>')
        lab = f"{m['s_mean']:.3f}" + (f" ± {m['s_sd']:.3f}" if m["s_sd"] else "")
        s.append(text(max(xm, x0 + (m["s_mean"] + m["s_sd"]) * pw) + 6, y2 + bh - 3, lab, 9.5, 500, MUTED))
    return "\n".join(s + ["</svg>"]), C2000, C200

# ------------------------------------------------------------------ per-class heat table (one purple ramp, light to dark)
def heat(v):
    lo, hi = np.array([0xF4, 0xF0, 0xFA]), np.array([0x4A, 0x1F, 0x8C])
    c = (lo + (hi - lo) * float(np.clip(v, 0, 1))).astype(int)
    return f"background:#{c[0]:02x}{c[1]:02x}{c[2]:02x};color:{'#fff' if v > .55 else INK}"

def per_class_table():
    head = "".join(f"<th>{a}<br><span>2,000</span></th><th>{a}<br><span>200</span></th>" for a in ORDER)
    rows = ""
    for k, lab in enumerate(LABELS + ["macro-F1"]):
        cells = ""
        for a in ORDER:
            for reg in ("pc2000", "pc200"):
                v = M[a][reg].mean() if lab == "macro-F1" else M[a][reg][k]
                cells += f'<td style="{heat(v)}">{v:.2f}</td>'
        rows += f'<tr class="{"tot" if lab == "macro-F1" else ""}"><th>{lab}</th>{cells}</tr>'
    return f'<table class="heat"><thead><tr><th></th>{head}</tr></thead><tbody>{rows}</tbody></table>'

# ------------------------------------------------------------------ tables computed from runs
def results_table():
    fmtp = lambda a: f"{M[a]['params']/1e6:.2f}M" if M[a]["params"] >= 1e6 else f"{M[a]['params']:,}"
    rows = ""
    for a in ORDER + ["final"]:
        b = "A2" if a == "final" else a; m = M[b]
        name = "Final model (A2)" if a == "final" else f"{a} · {TSHORT[a]}"
        small_s = f"{m['s_mean']:.4f}" + (f" ± {m['s_sd']:.4f}" if m["s_sd"] else "")
        rows += (f'<tr class="{"final" if a == "final" else ""}"><th><i style="background:{OWN[OWNER[b]]}"></i>{name}</th>'
                 f"<td>{fmtp(b)}</td><td>{m['train']:.2f}</td><td>{m['val']:.4f}</td><td>{m['acc']:.4f}</td>"
                 f"<td><b>{m['f1']:.4f}</b><span>{m['ci'][0]:.3f}–{m['ci'][1]:.3f}</span></td><td>{small_s}</td></tr>")
    return ('<table class="res"><thead><tr><th>Approach</th><th>Parameters</th><th>Training time (min)</th><th>Validation macro-F1</th>'
            '<th>Test accuracy</th><th>Test macro-F1<span>95% CI</span></th><th>Test macro-F1 (200 examples)</th></tr></thead>'
            f"<tbody>{rows}</tbody></table>")

def confusions_table():
    p2, p1 = np.array(get("A2")["test_pred"]), np.array(get("A1")["test_pred"])
    c2, c1 = confusion_matrix(y, p2, labels=range(6)), confusion_matrix(y, p1, labels=range(6))
    np.fill_diagonal(c2, 0); np.fill_diagonal(c1, 0)
    pairs = sorted(((c2[i, j], i, j) for i in range(6) for j in range(6) if c2[i, j]), reverse=True)[:6]
    rows = "".join(f"<tr><td>{LABELS[i]} → {LABELS[j]}</td><td>{n}</td><td>{100*n/np.sum(y==i):.1f}%</td><td>{c1[i,j]}</td></tr>" for n, i, j in pairs)
    return f'<table class="small"><thead><tr><th>True → predicted</th><th>A2</th><th>% of class</th><th>A1</th></tr></thead><tbody>{rows}</tbody></table>'

def reliability_table():
    rows = ""
    for a in ORDER:
        pr = np.array(get(a)["test_proba"]); conf, ok = pr.max(1), pr.argmax(1) == y
        rows += (f"<tr><td>{a}</td><td>{ece(pr):.3f}</td><td>{conf.mean():.2f}</td><td>{ok.mean():.2f}</td>"
                 f"<td>{int(np.sum(~ok & (conf > .9)))}</td></tr>")
    return ('<table class="small"><thead><tr><th></th><th>ECE</th><th>Mean conf.</th><th>Accuracy</th><th>Wrong at &gt;90% conf.</th></tr></thead>'
            f"<tbody>{rows}</tbody></table>")

def overlap():
    preds = {a: np.array(get(a)["test_pred"]) for a in ORDER}
    w2 = preds["A2"] != y
    allw = np.all([p != y for p in preds.values()], axis=0)
    return int(w2.sum()), int(allw.sum())

n_err, n_allwrong = overlap()
ds_svg, C2000, C200 = fig_datasize()

# sanity checks: prose below quotes these numbers
assert round(M["A2"]["f1"], 3) == 0.858 and round(M["A1"]["f1"], 3) == 0.767 and round(M["A2"]["s_mean"], 3) == 0.616
assert (n_err, n_allwrong) == (201, 52)

# ------------------------------------------------------------------ pages
HDR = '<header class="running"><span>Priors vs. Labels</span><span>Final report</span></header>'
sec = lambda n, t: f'<div class="sec"><span class="num">{n:02d}</span><h2>{t}</h2></div>'
pages = []

pages.append(f"""
<section class="page cover">
  <div class="cover-top"><div>CS 417 &nbsp;·&nbsp; Large Language Models</div><div>Open-Ended Lab &nbsp;·&nbsp; NUST SEECS</div></div>
  <div class="cover-main">
    <div class="eyebrow">Final report</div>
    <h1>Priors vs.<br>Labels</h1>
    <p class="cover-sub">How much can pretraining replace annotation? Emotion classification of short English tweets with 2,000 labels and one free T4 GPU.</p>
    <div class="cover-result"><b>{M['A2']['f1']:.3f}</b><span>test macro-F1 of the final model,<br>a fine-tuned 82M-parameter DistilRoBERTa</span></div>
  </div>
  <div class="cover-team">
    <div class="member"><span class="bar" style="background:{OWN['Asma']}"></span><div><b>Asma Imran Chaudhry</b><span>481920</span><em>Harness, Tasks 1–2, 4, 6, integration</em></div></div>
    <div class="member"><span class="bar" style="background:{OWN['Fatima']}"></span><div><b>Fatima tuz Zahra</b><span>478087</span><em>Task 3: A2 and A3</em></div></div>
    <div class="member"><span class="bar" style="background:{OWN['Emaan']}"></span><div><b>Emaan Khuram</b><span>481852</span><em>Task 3: A4 · Task 5</em></div></div>
  </div>
  <div class="cover-foot"><span>20 December 2026</span><span>github.com/asmaic/priors-vs-labels-emotion-classification</span></div>
</section>""")

pages.append(f"""
<section class="page">{HDR}
  {sec(1, "Summary")}
  <p class="lead">Every group received the same 2,000 labelled tweets, so we asked not only which model wins but <b>where each model’s knowledge comes from</b>: the labels, or pretraining. We compared four approaches that rely more and more on pretraining, under identical data, tuning and evaluation, and repeated every one with only 200 labels.</p>
  <div class="facts">
    <div><b>{M['A2']['f1']:.3f}</b><span>test macro-F1, final model A2<br>95% CI {M['A2']['ci'][0]:.3f} to {M['A2']['ci'][1]:.3f}</span></div>
    <div><b>+{100*(M['A2']['f1']-M['A1']['f1']):.1f}</b><span>points over the TF-IDF baseline<br>(+{100*(M['A2']['s_mean']-M['A1']['s_mean']):.0f} points at 200 labels)</span></div>
    <div><b>{M['A3']['s_mean']:.3f}</b><span>A3 at 200 labels: the larger<br>model collapses below baseline</span></div>
    <div><b>{100*n_allwrong/n_err:.0f}%</b><span>of A2’s errors are wrong in<br>all four approaches</span></div>
  </div>
  <p><b>Answer.</b> Pretraining was worth about 9 macro-F1 points at 2,000 labels and 20 at 200, but only when the method could turn a few labels into a decision rule efficiently. A small, fully fine-tuned encoder (A2) beat a six-times-larger decoder trained with LoRA (A3) and the same decoder prompted in context (A4). More prior knowledge did not guarantee robustness: A3 fell below the baseline at 200 labels, where prompting the same frozen weights did better.</p>
  {sec(2, "Setup and rules")}
  <table class="rules">
    <tr><th>Data</th><td><code>dair-ai/emotion</code> (split): the mandatory 2,000-tweet training subset (seed 42) and its first 200; the full validation and test sets (2,000 each). The other 14,000 tweets were never used.</td></tr>
    <tr><th>Tuning</th><td>Validation set only. Each final model predicted the test set once.</td></tr>
    <tr><th>Metric</th><td>Macro-F1 (headline), accuracy and confusion matrix, from scikit-learn on six classes, all through one shared <code>log_result()</code> function.</td></tr>
    <tr><th>Uncertainty</th><td>95% bootstrap CIs and paired bootstrap tests on test; 200-label runs repeated with seeds 42, 43, 44.</td></tr>
    <tr><th>Selection</th><td>Rule fixed before any test score: highest validation macro-F1; within 1 point, the cheaper model.</td></tr>
    <tr><th>Budget</th><td>Colab T4; longest single training run 2.7 min; largest model 496M parameters; no APIs.</td></tr>
  </table>
  <p class="note">Why macro-F1: joy outnumbers surprise 9.5 to 1. Always predicting <i>joy</i> scores 34.7% accuracy but only 0.086 macro-F1.</p>
</section>""")

APPROACH_ROWS = [
    ("A1", "TF-IDF (word 1-2 + char 2-5 grams, stop words removed) + Complement Naive Bayes",
     "The strongest model with no pretraining: every weight comes from the labels.",
     "78-setting grid over features, stop words, LogReg vs NB, C / alpha, class weights."),
    ("A2", "DistilRoBERTa (82M), full fine-tuning, new 6-way head",
     "Tests how much pretrained word knowledge adds on the same labels (Labs 06–07).",
     "lr {2e-5, 3e-5, 5e-5} × plain/weighted loss, early stopping on val macro-F1; RoBERTa-base tried once (0.866, lower). Chosen: lr 5e-5, weighted."),
    ("A3", "Qwen2.5-0.5B-Instruct + LoRA (q, k, v, o), class from the last token",
     "Larger causal decoder, parameter-efficient (Lab 08 + PEFT); 2.17M trainable weights.",
     "rank {8, 16} × lr {1e-4, 2e-4}, then weighted loss. Chosen: rank 16, lr 2e-4, plain loss."),
    ("A4", "The same Qwen2.5-0.5B, frozen; k retrieved examples in the prompt",
     "Same weights as A3 with no training: isolates in-context learning (Lab 10). Rank classification over six label tokens, so nothing to parse.",
     "Random balanced vs TF-IDF neighbours vs neighbours + one per class; k {6, 12, 18}; calibration on/off. Chosen: 12 neighbours, no calibration."),
]
pages.append(f"""
<section class="page">{HDR}
  {sec(3, "Approaches")}
  <p>The four approaches differ in kind, not only in hyperparameters. The pairs differ in one factor each: <b>A2 vs A3</b>, encoder vs decoder; <b>A3 vs A4</b>, identical weights, fine-tuning vs in-context learning. A4 selects its examples with A1’s TF-IDF retriever.</p>
  <table class="appr">
    <thead><tr><th></th><th>What</th><th>Why</th><th>Tuned on validation</th></tr></thead>
    <tbody>{''.join(f'<tr><th style="border-left:3px solid {OWN[OWNER[a]]}">{a}</th><td>{w}</td><td>{why}</td><td>{t}</td></tr>' for a, w, why, t in APPROACH_ROWS)}</tbody>
  </table>
  {sec(4, "Common results table")}
  {results_table()}
  <p class="note">Seed 42 for every 2,000-label run; the 200-example column is the mean ± sd over seeds 42, 43 and 44 (A1 is deterministic). A3 trains 2.17M of its 496M parameters; A4 trains none, and its cost moves to inference (1.6 min for validation + test, against 0.03 min for A2).</p>
  <p><b>Is the winner really better?</b> Paired bootstrap on the test set: A2 beats A3 by +2.6 points (95% CI +0.3 to +4.9), A1 by +9.1 (+6.5 to +11.9) and A4 by +36.4 (+33.0 to +39.5). None of the intervals include zero.</p>
</section>""")

pages.append(f"""
<section class="page">{HDR}
  {sec(5, "Data-size study: 2,000 vs 200 labels")}
  <figure>
    <div class="legend"><span><i style="background:{C2000}"></i>2,000 training labels</span><span><i style="background:{C200}"></i>200 training labels (mean ± sd, 3 seeds)</span></div>
    {ds_svg}
    <figcaption><b>Figure 1.</b> Test macro-F1 with 2,000 and with 200 training labels. The bar on the left of each row marks who built the approach.</figcaption>
  </figure>
  <ul class="tight">
    <li><b>Simplest vs best.</b> A2 keeps 72% of its score and finishes 20 points above A1 at 200 labels, more than ten times the seed spread. A1 keeps 54%: it can only weight words it has seen, and 20% of test words never occur in the 200 tweets.</li>
    <li><b>A3 collapses (33% kept, below the baseline).</b> LoRA’s randomly initialised head needs many updates, and 200 tweets give 13 per epoch. More prior knowledge is not more robust unless the adaptation method can use few labels.</li>
    <li><b>A4 keeps the most (76%)</b> because it never trains, but starts low. With identical weights, prompting beats LoRA at 200 labels (0.376 vs 0.274), while LoRA wins by 34 points at 2,000.</li>
  </ul>
  <h3 class="sub">Test F1 per emotion</h3>
  {per_class_table()}
</section>""")

HYP = [("H1", "Fine-tuned pretrained models (A2, A3) clearly beat the baseline", "A2 +9.1, A3 +6.6 points; both CIs exclude zero", "Supported"),
       ("H2", "200 labels hurt A1 the most and A4 the least", "Kept: A3 33%, A1 54%, A2 72%, A4 76%", "Partly: A4 least, but A3 loses most"),
       ("H3", "Frozen A4 scores below fine-tuned A3 (same weights)", "−33.9 points at 2,000 labels; +10.1 at 200", "Supported at 2,000; reversed at 200")]
pages.append(f"""
<section class="page">{HDR}
  {sec(6, "Hypotheses, checked")}
  <p>All three were written down before any model was trained; the notebook computes these verdicts from the logged runs.</p>
  <table class="hyp">{''.join(f'<tr><td class="k">{h}</td><td>{p}</td><td class="ev">{ev}</td><td class="v">{v}</td></tr>' for h, p, ev, v in HYP)}</table>
  {sec(7, "Error analysis of the final model (A2)")}
  <div class="cols">
    <div><h4>Most-confused pairs</h4>{confusions_table()}
      <p class="note">The expected <i>joy/love</i> and <i>fear/surprise</i> pairs top the list. The class-weighted loss halves <i>love → joy</i> but adds <i>joy → love</i>: more rare-class recall, less precision.</p></div>
    <div><h4>Reliability</h4>{reliability_table()}
      <p class="note">A2 has the lowest ECE but is over-confident: 125 of its {n_err} errors come with over 90% confidence. A1 is under-confident, but almost never wrong when sure.</p></div>
  </div>
  <h4>Ten errors read by hand</h4>
  <table class="errs">
    <tr><th>Label noise (3)</th><td>“i felt <b>brave and excited</b> and ventured forth with guitar…” labelled <i>love</i>; “time to <b>calm the hell down</b>” labelled <i>joy</i>; “i feel very <b>saddened</b> that the king…” labelled <i>joy</i>. Every model disagrees with the first two labels.</td></tr>
    <tr><th>Missing or misleading label (2)</th><td>“my heart is <b>tortured</b> by what i have done” expresses guilt, which is not one of the six classes. <i>Tortured</i> is a fear cue in training, so both tweets are pulled to <i>fear</i>.</td></tr>
    <tr><th>Mixed emotion (2)</th><td>“feeling rather <b>depressed anxious</b> all day”; “i feel <b>betrayed and angry and sad</b> at the same time”: no single label fits.</td></tr>
    <tr><th>Real model errors (3)</th><td>Context over keyword (anger told as a story around “i felt <b>terrible</b> for her”); contrast (“felt sad … <b>but</b> … reassured”); the fuzzy joy/love boundary (“the sweet scent of him”).</td></tr>
  </table>
  <p><b>Verdict.</b> {n_allwrong} of {n_err} errors ({100*n_allwrong/n_err:.0f}%) defeat all four approaches, and six of the ten hand-read errors are the labels’ fault or have no single right answer. The model’s own failures follow one pattern: it reads the emotion word more than the context.</p>
</section>""")

pages.append(f"""
<section class="page">{HDR}
  {sec(8, "Final choice: A2, fine-tuned DistilRoBERTa")}
  <p>The fixed rule picks A2 outright. Its validation macro-F1 (0.878) is 1.6 points above A3 (0.862), outside the 1-point tie band.</p>
  <table class="crit">
    <tr><th>Performance</th><td>0.858 test macro-F1 (CI 0.837 to 0.879), 0.900 accuracy; best of four, all gaps significant</td></tr>
    <tr><th>Training time</th><td>1.0 min on a T4; inference 0.03 min for 4,000 tweets (A3: 0.26, A4: 1.61)</td></tr>
    <tr><th>Model size</th><td>82M parameters: six times smaller than A3 and A4, about 400 times larger than A1</td></tr>
    <tr><th>Robustness</th><td>best 200-label score (0.616 ± 0.016), keeps 72%</td></tr>
  </table>
  <p><b>Trade-off accepted.</b> A2 needs a GPU and 400 times more parameters than the baseline, in return for +9 points overall and much better rare classes (<i>surprise</i> 0.58 → 0.73, <i>love</i> 0.70 → 0.78). It was also the smallest and fastest of the pretrained models, so it cost nothing against A3 or A4. If a CPU-only, instant and interpretable model were required, A1 is the fallback.</p>
  {sec(9, "Limitations and responsible use")}
  <ul class="tight">
    <li>One dataset and split; a single seed at 2,000 labels, so CIs cover test sampling but not training randomness there.</li>
    <li>Hashtag-derived labels are noisy, which caps every model and blurs the line between error and noise.</li>
    <li>Short English tweets that mostly say “i feel X”; transfer to longer, implicit or code-mixed text (such as Roman Urdu) is untested.</li>
    <li>A3 may be underestimated: 5 of 8 settings searched, every run peaked at the 5-epoch limit, and its 200-label runs reused the 2,000-label learning rate.</li>
    <li>A2 is over-confident and was not recalibrated; temperature scaling on validation would be the next step.</li>
  </ul>
  <p>An emotion classifier infers private mental states. It should not drive clinical, hiring, policing or surveillance decisions; its confident mistakes call for a human in the loop and calibrated thresholds; and performance across dialects and groups was not measured.</p>
  {sec(10, "Contributions")}
  <table class="contrib">
    <tr><th><i style="background:{OWN['Asma']}"></i>Asma Imran Chaudhry</th><td>Project design and plan; shared data split and evaluation harness; Task 1; Task 2 (A1) and the retriever; Task 4; results table, significance tests, hypothesis checks; Task 6; merging the three parts, the Task 5 written discussion (on Emaan’s analysis), repository and report.</td></tr>
    <tr><th><i style="background:{OWN['Fatima']}"></i>Fatima tuz Zahra</th><td>Task 3: A2 (encoder fine-tuning, RoBERTa comparison) and A3 (Qwen + LoRA), a shared training loop, all 2,000- and 200-label runs and their analysis (PR #2).</td></tr>
    <tr><th><i style="background:{OWN['Emaan']}"></i>Emaan Khuram</th><td>Task 3: A4 (rank-classification prompting, retrieval and calibration study, kNN and zero-shot controls); Task 5 error-analysis and reliability code (PR #1).</td></tr>
  </table>
</section>""")

CSS = f"""
@page {{ size: A4; margin: 0; }}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; background: #fff; color: {INK}; font-family: {SANS}; font-size: 10pt; line-height: 1.5; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
.page {{ width: 210mm; height: 297mm; padding: 16mm 18mm 14mm; position: relative; overflow: hidden; page-break-after: always; }}
.page:last-child {{ page-break-after: auto; }}
.running {{ display: flex; justify-content: space-between; font-size: 8pt; letter-spacing: .12em; text-transform: uppercase; color: {MUTED}; border-bottom: 1px solid {RULE}; padding-bottom: 6px; margin-bottom: 14px; }}
.sec {{ display: flex; align-items: baseline; gap: 12px; margin: 18px 0 8px; }}
.sec .num {{ font-family: {SERIF}; font-size: 13pt; color: {ACC}; }}
h2 {{ font-family: {SERIF}; font-weight: 600; font-size: 16pt; margin: 0; letter-spacing: -.01em; }}
h3.sub {{ font-size: 10pt; margin: 14px 0 6px; }}
h4 {{ margin: 12px 0 6px; font-size: 8.8pt; text-transform: uppercase; letter-spacing: .08em; color: {MUTED}; }}
p {{ margin: 0 0 9px; }}
.lead {{ font-size: 11pt; line-height: 1.55; }}
.note {{ color: {MUTED}; font-size: 8.8pt; line-height: 1.45; }}
b {{ font-weight: 600; }}
code {{ font-family: 'SF Mono', Menlo, monospace; font-size: 8.5pt; background: {TINT}; padding: 1px 4px; border-radius: 2px; }}
figure {{ margin: 8px 0 6px; }}
figcaption {{ font-size: 8.8pt; color: {MUTED}; margin-top: 6px; }}
figcaption b {{ color: {INK}; }}
table {{ border-collapse: collapse; width: 100%; }}
ul.tight {{ margin: 4px 0 10px; padding-left: 18px; }}
ul.tight li {{ margin-bottom: 5px; }}
.facts {{ display: grid; grid-template-columns: repeat(4, 1fr); border-top: 1px solid {RULE}; border-bottom: 1px solid {RULE}; margin: 6px 0 12px; }}
.facts div {{ padding: 11px 12px 9px; border-left: 1px solid {RULE}; }}
.facts div:first-child {{ border-left: 0; padding-left: 0; }}
.facts b {{ display: block; font-family: {SERIF}; font-size: 20pt; color: {ACC}; line-height: 1.1; margin-bottom: 4px; }}
.facts span {{ font-size: 8.5pt; color: {MUTED}; line-height: 1.35; display: block; }}
.rules th, .crit th, .contrib th {{ text-align: left; vertical-align: top; width: 110px; padding: 6px 10px 6px 0; font-size: 9pt; color: {MUTED}; font-weight: 600; border-top: 1px solid {RULE}; }}
.rules td, .crit td, .contrib td {{ padding: 6px 0; font-size: 9.3pt; border-top: 1px solid {RULE}; }}
.rules tr:last-child > *, .crit tr:last-child > *, .contrib tr:last-child > * {{ border-bottom: 1px solid {RULE}; }}
.contrib th {{ width: 150px; color: {INK}; }}
.contrib i, .res i {{ display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 7px; vertical-align: 0; }}
.appr {{ margin: 4px 0 6px; }}
.appr th, .appr td {{ font-size: 8.8pt; text-align: left; vertical-align: top; padding: 6px 8px 6px 0; border-top: 1px solid {RULE}; }}
.appr thead th {{ color: {MUTED}; font-weight: 600; border-top: 0; font-size: 8.3pt; text-transform: uppercase; letter-spacing: .06em; }}
.appr tbody th {{ font-family: {SERIF}; font-size: 11pt; padding-left: 8px; width: 34px; }}
.appr td:nth-child(2) {{ width: 30%; font-weight: 500; }}
.res {{ margin: 4px 0 8px; font-size: 9pt; }}
.res th, .res td {{ padding: 6px 6px; border-top: 1px solid {RULE}; text-align: right; vertical-align: top; }}
.res th:first-child {{ text-align: left; font-weight: 500; }}
.res thead th {{ font-size: 7.8pt; color: {MUTED}; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; vertical-align: bottom; border-top: 0; line-height: 1.3; }}
.res td, .res tbody th {{ white-space: nowrap; }}
.res thead th span, .res td span {{ display: block; font-size: 7.8pt; color: {MUTED}; font-weight: 400; text-transform: none; letter-spacing: 0; }}
.res tr.final > * {{ background: {TINT}; border-top: 1.5px solid {ACC}; }}
.res tr.final th {{ font-weight: 600; }}
.legend {{ display: flex; gap: 18px; font-size: 8.8pt; margin-bottom: 4px; }}
.legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }}
.heat {{ font-size: 8.6pt; }}
.heat th, .heat td {{ padding: 5px 4px; text-align: center; border: 2px solid #fff; }}
.heat thead th {{ font-weight: 600; font-size: 8.6pt; }}
.heat thead th span {{ font-weight: 400; color: {MUTED}; font-size: 7.6pt; }}
.heat tbody th {{ text-align: left; font-weight: 500; width: 70px; }}
.heat tr.tot th {{ font-weight: 600; }}
.heat tr.tot td {{ font-weight: 600; }}
.hyp td {{ padding: 7px 8px 7px 0; border-top: 1px solid {RULE}; vertical-align: top; font-size: 9.2pt; }}
.hyp tr:last-child td {{ border-bottom: 1px solid {RULE}; }}
.hyp .k {{ width: 34px; font-family: {SERIF}; font-size: 11.5pt; color: {ACC}; font-weight: 600; }}
.hyp .ev {{ color: {MUTED}; width: 34%; }}
.hyp .v {{ font-weight: 600; width: 22%; }}
.cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
.small {{ font-size: 8.8pt; }}
.small th, .small td {{ padding: 4px 4px; border-top: 1px solid {RULE}; text-align: right; }}
.small th:first-child, .small td:first-child {{ text-align: left; }}
.small thead th {{ color: {MUTED}; font-weight: 600; font-size: 8pt; border-top: 0; vertical-align: bottom; }}
.errs th {{ text-align: left; vertical-align: top; width: 120px; padding: 6px 10px 6px 0; font-size: 8.8pt; border-top: 1px solid {RULE}; }}
.errs td {{ padding: 6px 0; font-size: 8.8pt; border-top: 1px solid {RULE}; }}
.errs tr:last-child > * {{ border-bottom: 1px solid {RULE}; }}
.cover {{ background: {DEEP}; color: #fff; padding: 22mm 22mm 18mm; display: flex; flex-direction: column; }}
.cover-top {{ display: flex; justify-content: space-between; font-size: 8.5pt; letter-spacing: .14em; text-transform: uppercase; color: #B9A9DA; border-bottom: 1px solid #4A3670; padding-bottom: 10px; }}
.cover-main {{ margin-top: 46mm; }}
.eyebrow {{ font-size: 9pt; letter-spacing: .2em; text-transform: uppercase; color: #C9B8F0; margin-bottom: 14px; }}
.cover h1 {{ font-family: {SERIF}; font-weight: 600; font-size: 64pt; line-height: .98; margin: 0 0 22px; letter-spacing: -.02em; }}
.cover-sub {{ font-size: 13pt; line-height: 1.5; color: #E4DAF7; max-width: 128mm; margin-bottom: 28px; }}
.cover-result {{ display: flex; align-items: center; gap: 16px; border-left: 2px solid #8F7BC4; padding-left: 16px; }}
.cover-result b {{ font-family: {SERIF}; font-size: 34pt; font-weight: 600; color: #fff; }}
.cover-result span {{ font-size: 10pt; color: #C9B8F0; line-height: 1.4; }}
.cover-team {{ margin-top: auto; display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; border-top: 1px solid #4A3670; padding-top: 16px; }}
.member {{ display: flex; gap: 10px; }}
.member .bar {{ width: 3px; flex: none; }}
.member b {{ display: block; font-size: 10.5pt; }}
.member span {{ display: block; font-size: 9pt; color: #B9A9DA; }}
.member em {{ display: block; font-style: normal; font-size: 9pt; color: #E4DAF7; margin-top: 4px; }}
.cover-foot {{ display: flex; justify-content: space-between; font-size: 8.5pt; color: #B9A9DA; margin-top: 16px; }}
"""

open(OUT_HTML, "w").write(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Priors vs. Labels: Final Report</title>'
                          f"<style>{CSS}</style></head><body>{''.join(pages)}</body></html>")
if "--html-only" not in sys.argv:
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT_PDF}", OUT_HTML],
                   check=True, capture_output=True)
    print("wrote", OUT_PDF)

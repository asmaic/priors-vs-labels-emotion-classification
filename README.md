# Priors vs. Labels

**How much can pretraining replace annotation?** Emotion classification of short English tweets ([dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion)) with only 2,000 labelled examples and one free Colab T4 GPU.

CS 417 Large Language Models, Open-Ended Lab, NUST SEECS.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/asmaic/priors-vs-labels-emotion-classification/blob/main/LLM_OpenEnded_Lab_Emotion_Classification_Group.ipynb) Runtime → Change runtime type → T4 GPU, then Runtime → Run all (about an hour).

## The idea

Every group gets the same 2,000 labels, so we ask where each model's knowledge comes from: the labels, or pretraining. We compare four approaches, each leaning more on pretraining than the last:

| | Approach | Pretrained params | How labels are used | Owner |
|---|---|---|---|---|
| A1 | TF-IDF + Complement Naive Bayes (baseline) | 0 | learns every weight | Asma |
| A2 | Fine-tuned DistilRoBERTa | 82M | full fine-tuning | Fatima |
| A3 | Qwen2.5-0.5B-Instruct + LoRA, last-token head | 494M | trains under 1% of weights | Fatima |
| A4 | Same Qwen2.5-0.5B, frozen, retrieval-based few-shot | 494M | examples in the prompt only | Emaan |

A3 and A4 share identical weights, so comparing them isolates fine-tuning against in-context learning. All tuning uses the validation set; each final model sees the test set once; the final model is picked by a rule fixed in advance.

The final report is [`docs/Report_Priors_vs_Labels.pdf`](docs/Report_Priors_vs_Labels.pdf).

## Results

All runs on a Colab T4, seed 42; the 200-label column is the mean ± sd over seeds 42, 43 and 44.

| Approach | Parameters | Training time (min) | Validation macro-F1 | Test accuracy | Test macro-F1 | Test macro-F1 (200 examples) |
|---|---|---|---|---|---|---|
| A1 TF-IDF + Complement NB (baseline) | 205,662 | 0.01 | 0.806 | 0.830 | 0.767 | 0.413 |
| A2 DistilRoBERTa fine-tuned | 82.12M | 1.00 | **0.878** | **0.900** | **0.858** | **0.616 ± 0.016** |
| A3 Qwen2.5-0.5B + LoRA | 496.21M (2.17M trainable) | 2.53 | 0.862 | 0.892 | 0.832 | 0.274 ± 0.016 |
| A4 Qwen2.5-0.5B few-shot (frozen) | 494.03M (0 trainable) | 0 | 0.511 | 0.577 | 0.495 | 0.376 ± 0.010 |
| **Final model: A2** | 82.12M | 1.00 | 0.878 | 0.900 | 0.858 (95% CI 0.837 to 0.879) | 0.616 ± 0.016 |

![Test macro-F1 with 2,000 and with 200 training labels](docs/figures/datasize.png)

With 10 times fewer labels, the fine-tuned encoder (A2) holds up best in absolute terms. The LoRA decoder (A3) collapses below the baseline, and prompting (A4) loses the smallest share but starts low.

![Test macro-F1 against model size](docs/figures/quality_vs_size.png)

The best model is not the biggest: A2 has 82M parameters, six times fewer than A3 and A4.

![Test F1 per emotion](docs/figures/per_class_f1.png)

The rare classes (*love*, *surprise*) are where the approaches differ most, and where 200 labels hurt most.

![Final model: confusion matrix and reliability](docs/figures/final_model.png)

A2's remaining errors sit on the *joy/love* and *fear/surprise* boundaries. Its reliability curve lies below the diagonal, so it is over-confident; the baseline is under-confident.

**What we found**
* **Pretraining pays, when the method can use few labels.** The small fully fine-tuned encoder (A2) beats the baseline by 9 points at 2,000 labels and 20 points at 200, and beats a six-times-larger LoRA decoder (A3) by 2.6 points (paired bootstrap CI +0.3 to +4.9).
* **More prior knowledge is not automatically more robust.** A3 collapses to 0.274 at 200 labels, below the baseline; with the same weights, in-context prompting (A4) does better there (0.376), while fine-tuning wins by 34 points at 2,000 labels.
* **A quarter of A2's errors defeat all four approaches**, mostly label noise, mixed emotions or emotions outside the six labels. The rest come from reading the emotion word rather than the context. A2 is also over-confident: 62% of its errors are made with over 90% confidence.

Hypotheses fixed before training: H1 (pretrained fine-tuning beats the baseline) supported; H2 (A1 loses most, A4 least at 200 labels) partly; H3 (frozen A4 below fine-tuned A3) supported at 2,000 labels, reversed at 200.

## Repository

```
LLM_OpenEnded_Lab_Emotion_Classification_Group.ipynb   the single submission notebook (runs end to end on a T4)
docs/Report_Priors_vs_Labels.pdf                       final report
docs/figures/                                          README figures
docs/src/                                              scripts that build the report and figures from the logged runs
parts/                                                 each member's working notebook and results_<name>.json
```

## Run it

Open the notebook in Google Colab, choose `Runtime -> Change runtime type -> T4 GPU`, then `Runtime -> Run all` (about an hour; each training run takes under 3 minutes).

## How we work

1. Each member works on their own branch: `fatima/a2-a3`, `emaan/a4-task5`.
2. Commit your working notebook to `parts/` along with `results_<name>.json` (from `save_results(...)`), and keep commits small and descriptive, e.g. `A2: tune learning rate on validation`.
3. Open a pull request into `main`. Asma merges the cells into the main notebook and reruns it end to end.

Each member's contribution is visible in the commit history and under **Insights -> Contributors**.

## Team

| Member | Registration No. | Responsibilities |
|---|---|---|
| Asma Imran Chaudhry | 481920 | Data split, evaluation harness, Task 1, Task 2 (A1), Task 4, results table, Task 6, report |
| Fatima tuz Zahra | 478087 | Task 3: A2 and A3 |
| Emaan Khuram | 481852 | Task 3: A4; Task 5 error analysis |

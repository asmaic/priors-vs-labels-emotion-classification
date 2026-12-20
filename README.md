# Priors vs. Labels

**How much can pretraining replace annotation?** Emotion classification of short English tweets ([dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion)) with only 2,000 labelled examples and one free Colab T4 GPU.

CS 417 Large Language Models, Open-Ended Lab, NUST SEECS.

## The idea

Every group gets the same 2,000 labels, so we ask where each model's knowledge comes from: the labels, or pretraining. We compare four approaches, each leaning more on pretraining than the last:

| | Approach | Pretrained params | How labels are used | Owner |
|---|---|---|---|---|
| A1 | TF-IDF + Complement Naive Bayes (baseline) | 0 | learns every weight | Asma |
| A2 | Fine-tuned DistilRoBERTa | 82M | full fine-tuning | Fatima |
| A3 | Qwen2.5-0.5B-Instruct + LoRA, last-token head | 494M | trains under 1% of weights | Fatima |
| A4 | Same Qwen2.5-0.5B, frozen, retrieval-based few-shot | 494M | examples in the prompt only | Emaan |

A3 and A4 share identical weights, so comparing them isolates fine-tuning against in-context learning. All tuning uses the validation set; each final model sees the test set once; the final model is picked by a rule fixed in advance.

The full plan (design, specs, schedule) is in [`docs/Project_Plan_Priors_vs_Labels.pdf`](docs/Project_Plan_Priors_vs_Labels.pdf).

## Results so far

| Approach | Params | Train (min) | Val macro-F1 | Test acc | Test macro-F1 | Test macro-F1 (200 labels) | Status |
|---|---|---|---|---|---|---|---|
| A1 TF-IDF + Complement NB | 205,662 | 0.01 | 0.806 | 0.830 | **0.767** (95% CI 0.740 to 0.791) | 0.413 | done |
| A2 DistilRoBERTa | | | | | | | in progress |
| A3 Qwen2.5-0.5B + LoRA | | | | | | | in progress |
| A4 Qwen2.5-0.5B few-shot | | | | | | | in progress |

The notebook builds this table automatically from logged runs.

## Repository

```
LLM_OpenEnded_Lab_Emotion_Classification_Group.ipynb   the single submission notebook (runs end to end on a T4)
docs/Project_Plan_Priors_vs_Labels.pdf                 project plan and work split
parts/                                                 each member's working notebook and results_<name>.json
```

## Run it

Open the notebook in Google Colab, choose `Runtime -> Change runtime type -> T4 GPU`, then `Runtime -> Run all`.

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
| Emaan | | Task 3: A4; Task 5 error analysis |

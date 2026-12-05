# Hallucination Detection in Large Language Models

CS 580 project. We test whether repeated answers to the same question can flag an incorrect LLM answer, comparing three black-box detectors: Semantic Entropy, Answer Disagreement, and a SelfCheckGPT-inspired NLI contradiction score.

The full write-up is in [`report.md`](report.md).

## Research Question

How effectively can semantic uncertainty identify incorrect LLM-generated answers compared with baseline detection methods?

## Overview

For each TriviaQA question, Qwen3.5 0.8B gives one **primary answer** (greedy decoding). We then draw **ten stochastic samples** (temperature 0.7) and score the primary answer with three detectors. Detector scores are compared against manually audited correctness labels, with incorrect answers as the positive class.

| Detector | What it measures | Uses the primary answer? |
|---|---|---|
| Semantic Entropy | Shannon entropy over embedding-based clusters of the ten samples | No |
| Answer Disagreement | Fraction of samples outside the largest cluster (`1 - max cluster size / 10`) | No |
| SelfCheck NLI adaptation | Mean contradiction probability of the primary answer against each sample, from `potsawee/deberta-v3-large-mnli` | Yes |

Semantic Entropy here is an embedding-based adaptation, not the likelihood-based original. The NLI detector is an adaptation of SelfCheckGPT, not a full reproduction.

## Experimental Setup

| Component | Configuration |
|---|---|
| Dataset | TriviaQA (`rc.nocontext`, validation split) |
| Evaluation questions | 175 |
| Primary answer | 1 per question, temperature 0.0 |
| Stochastic samples | 10 per question, temperature 0.7 (1,750 total) |
| Generation limits | 32 new tokens, 512-token context, thinking off |
| LLM | Qwen3.5 0.8B via Ollama |
| Embedding model | `nomic-embed-text` |
| Clustering | Cosine similarity >= 0.75, connected components |
| NLI model | `potsawee/deberta-v3-large-mnli` (CPU inference) |
| Labels | Audited per question: 80 correct, 95 incorrect |

### How the 175 questions were chosen

An initial 50-question pilot had only 7 correct answers, too few to compare detectors. (The raw pilot data is not included in this repository.) We then built a larger set:

1. Drew 700 candidate questions (seed 580) from the validation split, excluding the pilot questions, and generated a greedy primary answer for each.
2. Screened answers by normalized exact match against the TriviaQA aliases: 75 of 700 matched.
3. Kept all 75 matches plus 100 non-matches sampled at random (seed 580).
4. Audited all 175 answers and recorded a verdict, notes, source URL and evidence.

The audit found 72 correct and 3 incorrect among the 75 matches, and 8 correct and 92 incorrect among the 100 non-matches.

**This is a stratified set, not a random sample.** Because every exact match was kept, the set contains far more correct answers than a random sample would: its error rate is 54.3%, while reweighting the two strata to the 700 candidates implies a model error rate of roughly 83%. All metrics below describe this evaluation set only.

## Results

n = 175 (95 incorrect, 80 correct). Intervals are 95% percentile intervals from 5,000 paired bootstrap resamples of questions (seed 42).

| Detector | AUROC (95% CI) | Average Precision (95% CI) |
|---|---|---|
| Semantic Entropy | 0.6907 [0.6131, 0.7661] | 0.7223 [0.6290, 0.8111] |
| Answer Disagreement | 0.6759 [0.5967, 0.7522] | 0.6957 [0.6051, 0.7881] |
| SelfCheck NLI adaptation | **0.8621** [0.8059, 0.9132] | **0.8721** [0.7973, 0.9355] |

Chance level is 0.5 for AUROC and 0.543 (the incorrect-answer prevalence) for AP.

### Paired bootstrap differences

| Comparison | AUROC difference (95% CI) | AP difference (95% CI) |
|---|---|---|
| SelfCheck NLI - Semantic Entropy | +0.171 [0.103, 0.244] | +0.149 [0.064, 0.234] |
| SelfCheck NLI - Answer Disagreement | +0.186 [0.114, 0.261] | +0.175 [0.088, 0.259] |
| Semantic Entropy - Answer Disagreement | +0.015 [-0.004, 0.033] | +0.027 [0.003, 0.052] |

The NLI adaptation's gains over both baselines exclude zero on both metrics. Semantic Entropy over Answer Disagreement is small: its AUROC interval includes zero, and its AP interval only just excludes it.

### Interpreting the results

- Semantic Entropy and Answer Disagreement depend only on the ten samples. The NLI score also depends on the primary answer, so part of its advantage may come from using that extra information rather than from the method itself.
- Because of the stratified design, the pooled NLI advantage may be partly inflated. Within each screening stratum the AUROCs were lower and closer together, but those strata contain very few examples of one class (3 incorrect in the exact-match group, 8 correct in the non-match group), so they are only a rough check.

## Reproducing the Experiment

See [`docs/setup.md`](docs/setup.md) for the environment. Pipeline order, run from the repository root:

| Step | Script | Output |
|---|---|---|
| 1. Select candidates (see note below) | `scripts/select_expansion_candidates.py` | `data/raw/expansion_candidates.json` |
| 2. Greedy primary answers | `scripts/generate_expansion_primary.py` | `data/raw/expansion_primary_answers.json` |
| 3. Alias screening | `scripts/assess_expansion_correctness.py` | `data/raw/expansion_initial_assessment.*` |
| 4. Audit shortlist | `scripts/create_expansion_audit_shortlist.py` | `data/audit/expansion_manual_audit_shortlist.csv` |
| 5. Audit | manual verification | `data/audit/expansion_manually_verified.csv` |
| 6. Ten samples per question | `src/generation/sample_expansion.py` | `data/processed/expansion_sampled_answers.json` |
| 7. Semantic Entropy and Disagreement | `src/entropy/calculate_expansion_scores.py` | `data/processed/expansion_detector_scores.csv` |
| 8. SelfCheck NLI scores | see note below | `results/selfcheck_nli/scores.csv` |
| 9. Metrics and bootstrap | `src/analysis/selfcheck_nli_comparison/compare_detectors.py` | `results/selfcheck_nli_comparison/` |
| 10. Summary table and figures | `consolidate_results.py`, `plot_comparison.py` (same folder) | `final_detector_comparison.csv`, `figures/` |

The final scores and metrics are included, so results can be checked without rerunning generation. Requires Ollama with `qwen3.5:0.8b` and `nomic-embed-text` pulled.

> **Note on step 1.** The script excludes the pilot questions by reading their IDs from `data/raw/answer.json`, which is not included. The selected candidates are already saved in `data/raw/expansion_candidates.json`, so step 1 does not need to be rerun to reproduce the results.

> **Note on step 8.** The precomputed NLI scores are in `results/selfcheck_nli/scores.csv`, with settings in `results/selfcheck_nli/metrics.json`. The NLI step additionally needs PyTorch and Hugging Face Transformers, which are not listed in `requirements.txt`.

## Repository Structure

```text
.
├── README.md
├── report.md                      # technical report
├── project_proposal.md
├── slides.md
├── requirements.txt
├── generate.py                    # Ollama answer-generation helper
├── data/
│   ├── raw/                       # candidates, primary answers, alias screening
│   ├── audit/                     # audit shortlist, verified labels, validation sheet
│   └── processed/                 # ten samples per question, SE/AD scores
├── docs/
│   ├── setup.md
│   ├── experiment_methodology.md
│   └── final_report.md
├── src/
│   ├── generation/                # answer generation and sampling
│   ├── entropy/                   # clustering, entropy, disagreement
│   ├── evaluation/                # evaluation scripts
│   ├── audit/                     # audit helper scripts
│   └── analysis/selfcheck_nli_comparison/   # final three-detector comparison
├── scripts/                       # candidate selection, analysis, summaries
└── results/
    ├── metrics/
    │   └── expansion_manually_verified/     # SE/AD results on the 175 audited questions
    ├── selfcheck_nli/                       # NLI scores and settings
    ├── selfcheck_nli_comparison/            # final comparison tables and figures
    └── plots/                               # earlier plots
```

Some files under `results/metrics/` and `results/plots/`, and `data/audit/independent_validation_completed.xlsx`, come from the earlier 50-question pilot, whose raw data is not included. They are not the final results. The numbers in this README and in `report.md` come from `results/selfcheck_nli_comparison/`.

## Limitations

- 175 questions from one dataset, selected with a stratified design that does not match the model's natural error rate.
- One small model (Qwen3.5 0.8B), one sampling temperature, ten samples per question.
- Labels involve judgment and were not independently double-annotated for the full set.
- Semantic Entropy uses embedding clustering instead of token likelihoods or entailment, and connected components can chain distinct answers into one cluster.
- The clustering threshold (0.75) and the 0.5 decision threshold were not systematically tuned.
- Results may not generalize to other models, datasets, or kinds of hallucination.

## Conclusion

On this audited TriviaQA set, all three detectors ranked incorrect answers above chance. The SelfCheck NLI adaptation was clearly the strongest (AUROC 0.862, AP 0.872), while Semantic Entropy was only slightly better than the Answer Disagreement baseline. Larger, randomly sampled evaluations across several models are needed before drawing general conclusions.

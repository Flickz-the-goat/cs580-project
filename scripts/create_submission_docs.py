from pathlib import Path

docs = Path("docs")
docs.mkdir(exist_ok=True)

report = """# Hallucination Detection in Large Language Models

## Abstract

This pilot study investigates whether uncertainty derived from multiple generated answers can help identify incorrect answers from a large language model. Semantic Entropy was compared with Answer Disagreement using 50 TriviaQA questions and independently audited labels. Semantic Entropy achieved an AUROC of 0.7741 and Average Precision of 0.9569. Answer Disagreement achieved an AUROC of 0.7724 and Average Precision of 0.9546. Paired bootstrap confidence intervals included zero for both metric differences. These findings suggest similar performance in this pilot and do not establish a meaningful advantage for either detector.

## 1. Introduction

Large language models can generate fluent but factually incorrect responses. Identifying these incorrect answers without manually checking every response is an important challenge.

Research question:

How effectively can semantic uncertainty identify incorrect LLM-generated answers compared with a baseline detection method?

This study compares Semantic Entropy with Answer Disagreement.

## 2. Methodology

### Dataset

The pilot used 50 TriviaQA questions with independently audited correctness labels.

- Incorrect: 43
- Correct: 7
- Total: 50

### Answer Generation

- Model: Qwen3.5 0.8b through Ollama
- Generations per question: 10
- Temperature: 0.7

### Embeddings and Semantic Clustering

- Embedding model: nomic-embed-text:latest
- Clustering threshold: 0.75

Generated answers were grouped into semantic clusters.

### Semantic Entropy

Semantic Entropy was estimated using the distribution of generated answers across semantic clusters:

H = -sum(p_i * log2(p_i))

Higher entropy represents a less concentrated cluster distribution.

This is a semantic-clustering-based entropy implementation and should not be described as an exact reproduction of every component of the original Semantic Entropy methodology.

### Answer Disagreement

The baseline score was calculated as:

D = 1 - (largest cluster count / total generations)

Higher disagreement indicates that generated answers are distributed across more clusters.

### Evaluation

The detectors were evaluated using:

- AUROC
- Average Precision
- 5,000 paired stratified bootstrap repetitions
- Confidence intervals
- Paired metric differences
- Score distributions
- Exploratory threshold analysis

Incorrect answers were treated as the positive class.

## 3. Results

### Overall Performance

| Detector | AUROC | Average Precision |
|---|---:|---:|
| Semantic Entropy | 0.7741 | 0.9569 |
| Answer Disagreement | 0.7724 | 0.9546 |

### Bootstrap Confidence Intervals

| Detector | Metric | Estimate | 95% CI |
|---|---|---:|---|
| Semantic Entropy | AUROC | 0.7741 | [0.6312, 0.8953] |
| Semantic Entropy | AP | 0.9569 | [0.9295, 0.9800] |
| Answer Disagreement | AUROC | 0.7724 | [0.6312, 0.8937] |
| Answer Disagreement | AP | 0.9546 | [0.9274, 0.9778] |

### Paired Comparison

| Metric | Difference | 95% CI |
|---|---:|---|
| AUROC | 0.001661 | [-0.039867, 0.043189] |
| AP | 0.002334 | [-0.006143, 0.012534] |

Both intervals include zero. The experiment does not establish that Semantic Entropy outperforms Answer Disagreement.

### Average Precision Prevalence Reference

Incorrect answers represented 86% of the dataset.

| Detector | AP | Prevalence Reference |
|---|---:|---:|
| Semantic Entropy | 0.9569 | 0.8600 |
| Answer Disagreement | 0.9546 | 0.8600 |

The AP values must be interpreted in light of this class imbalance.

### Score Distributions

| Detector | Correct Mean | Incorrect Mean |
|---|---:|---:|
| Semantic Entropy | 0.8124 | 1.7266 |
| Answer Disagreement | 0.2000 | 0.4442 |

Both detectors had higher mean scores for incorrect answers.

The Spearman correlation between detector scores was 0.9688, indicating highly similar score rankings.

### Exploratory Threshold Analysis

| Metric | Value |
|---|---:|
| Precision | 0.8696 |
| Recall | 0.9302 |
| F1 | 0.8989 |
| Accuracy | 0.8200 |
| Balanced Accuracy | 0.5365 |
| True Positives | 40 |
| False Positives | 6 |
| True Negatives | 1 |
| False Negatives | 3 |

The thresholds were selected and evaluated on the same dataset. These results are exploratory, not independently validated.

## 4. Discussion

Both detectors demonstrated similar ranking performance. Semantic Entropy achieved slightly higher AUROC and Average Precision, but the paired bootstrap confidence intervals included zero.

Both detectors had higher mean uncertainty scores for incorrect answers. However, their scores were highly correlated because they were derived from the same semantic-cluster distributions.

Threshold analysis yielded high recall but also flagged six of the seven correct answers. The limited number of correct answers makes these threshold results unreliable for generalization.

## 5. Limitations

1. The sample contained only 50 questions.
2. The dataset was imbalanced, with 43 incorrect and 7 correct answers.
3. Both detectors used the same semantic clusters.
4. Thresholds were selected on the evaluation sample.
5. Only one local answer model was evaluated.
6. Generation settings and clustering threshold may influence results.
7. The results may not generalize to other datasets or models.
8. The entropy implementation is a semantic-clustering-based estimate, not an exact reproduction of the original Semantic Entropy method.

## 6. Conclusion

Semantic Entropy achieved an AUROC of 0.7741 and Average Precision of 0.9569. Answer Disagreement achieved an AUROC of 0.7724 and Average Precision of 0.9546.

The differences were small, and paired bootstrap confidence intervals included zero. This pilot therefore does not establish a meaningful advantage for either detector.

Future work should use larger and more balanced datasets, additional models, independent threshold selection, and further detection methods.

## 7. Figures

Figures are located in results/plots/.

Recommended figures:

- audited_detector_comparison.png
- detector_comparison_roc.png
- detector_comparison_pr.png
- bootstrap_auroc_distributions.png
- semantic_entropy_score_distribution.png
- answer_disagreement_score_distribution.png
- paired_auroc_difference.png
- paired_ap_difference.png
- final_auroc_comparison.png
- final_ap_comparison.png
"""

methodology = """# Experiment Methodology

## Research Question

How effectively can semantic uncertainty identify incorrect LLM-generated answers compared with a baseline detection method?

## Dataset

- TriviaQA pilot
- 50 questions
- 43 incorrect answers
- 7 correct answers
- Incorrect answers treated as the positive class

## Generation

- Qwen3.5 0.8b through Ollama
- 10 generations per question
- Temperature 0.7

## Embeddings and Clustering

- nomic-embed-text:latest
- Similarity threshold: 0.75

## Detectors

Semantic Entropy: entropy of the semantic-cluster probability distribution using base 2.

Answer Disagreement: 1 - largest cluster count / total generations.

Both detectors were derived from the same semantic clusters.

## Evaluation

- AUROC
- Average Precision
- 5,000 paired stratified bootstrap repetitions
- Bootstrap confidence intervals
- Paired metric differences
- Score distributions
- Question-level error analysis
- Exploratory threshold analysis

Threshold results are exploratory because the thresholds were selected using the evaluated sample.
"""

checklist = """# Submission Checklist

## Evaluation
- [x] 50-question pilot evaluated
- [x] Correctness audit completed
- [x] Audit corrections applied
- [x] Semantic Entropy evaluated
- [x] Answer Disagreement evaluated
- [x] AUROC and AP computed
- [x] Bootstrap confidence intervals computed
- [x] Paired comparisons computed
- [x] Error analysis completed
- [x] Exploratory threshold analysis completed

## Deliverables
- [x] Summary metrics CSV
- [x] Final AUROC plot
- [x] Final AP plot
- [x] ROC and PR plots
- [x] Bootstrap plots
- [ ] References added
- [ ] Dependency instructions documented
- [ ] Report reviewed
- [ ] Git repository verified
- [ ] Final submission review
"""

readme = """# Hallucination Detection in Large Language Models

Pilot comparison of semantic-clustering-based Semantic Entropy and Answer Disagreement for identifying incorrect LLM-generated answers.

## Research Question

How effectively can semantic uncertainty identify incorrect LLM-generated answers compared with a baseline detection method?

## Experimental Setup

- Dataset: 50 TriviaQA questions
- Model: Qwen3.5 0.8b via Ollama
- Generations per question: 10
- Temperature: 0.7
- Embeddings: nomic-embed-text:latest
- Clustering threshold: 0.75
- Incorrect answers: 43
- Correct answers: 7

## Results

| Detector | AUROC | Average Precision |
|---|---:|---:|
| Semantic Entropy | 0.7741 | 0.9569 |
| Answer Disagreement | 0.7724 | 0.9546 |

Paired bootstrap confidence intervals included zero for both differences. This pilot does not establish that either detector outperforms the other.

## Structure

- src/generation/: answer generation
- src/entropy/: entropy analysis
- src/evaluation/: evaluation
- src/audit/: audit scripts
- data/: data and audits
- results/metrics/: metrics
- results/plots/: plots
- docs/: documentation

See docs/final_report.md for the report.
See docs/experiment_methodology.md for methodology.

## Caveat

This is a small, imbalanced pilot. Threshold results are exploratory. Both detectors are derived from the same semantic clusters.
"""

(docs / "final_report.md").write_text(report, encoding="utf-8")
(docs / "experiment_methodology.md").write_text(methodology, encoding="utf-8")
(docs / "submission_checklist.md").write_text(checklist, encoding="utf-8")
Path("README.md").write_text(readme, encoding="utf-8")

print("Documentation created successfully.")
print("docs/final_report.md")
print("docs/experiment_methodology.md")
print("docs/submission_checklist.md")
print("README.md")
# Experimental Methodology

## 1. Overview

This project investigates how effectively semantic uncertainty and answer-level disagreement can detect incorrect Large Language Model (LLM) answers. We also evaluate a SelfCheck NLI-based adaptation as an additional detection approach.

Our research question is:

> How effectively can semantic uncertainty identify incorrect LLM-generated answers compared with baseline detection methods?

We evaluate three approaches:

1. **Semantic Entropy** — an embedding-based approach that groups semantically similar sampled answers and measures uncertainty across clusters.
2. **Answer Disagreement** — a baseline that measures the degree of variation among generated answers.
3. **SelfCheck NLI Adaptation** — a contradiction-based detector that uses Natural Language Inference (NLI) to compare sampled answers against an evaluated answer.

## 2. Dataset

We use a subset of 175 questions from TriviaQA for evaluation. Each question is provided to a locally running LLM, which generates multiple answers under stochastic sampling.

The dataset contains both correct and incorrect generated answers. Each evaluated question is manually audited, and the answer-level correctness labels are used as ground truth for detector evaluation.

| Dataset characteristic | Value |
|---|---|
| Dataset | TriviaQA |
| Questions | 175 |
| Samples per question | 10 |
| Total generated answers | 1,750 |
| Correct answers | 80 |
| Incorrect answers | 95 |

Incorrect answers are treated as the positive class for classification and evaluation.

## 3. Answer Generation

We use Qwen3.5 0.8B running locally through Ollama to generate answers.

| Parameter | Value |
|---|---|
| Model | Qwen3.5 0.8B |
| Inference framework | Ollama |
| Temperature | 0.7 |
| Samples per question | 10 |

Multiple answers are generated for each question using stochastic sampling. Sampling enables us to observe variation in the model's responses and provides the data required for uncertainty and disagreement-based detection.

## 4. Semantic Entropy

Semantic Entropy is implemented as an embedding-based adaptation of the semantic uncertainty framework.

### 4.1 Embedding generation

We use the `nomic-embed-text` embedding model to represent generated answers in embedding space.

### 4.2 Semantic clustering

Generated answers for each question are grouped into semantic clusters using embedding similarity and a similarity threshold of 0.75.

Answers that are sufficiently similar are grouped together, allowing semantically equivalent responses to be treated as the same answer category rather than as distinct answers based solely on wording.

### 4.3 Entropy calculation

The frequency of each semantic cluster is used to calculate entropy across the cluster distribution.

The resulting semantic entropy score represents the degree of variation across semantically distinct answers. Higher semantic entropy indicates greater uncertainty or variation in the model's responses.

This implementation is an embedding-based clustering adaptation and is not a reproduction of the original likelihood-based Semantic Entropy method.

## 5. Answer Disagreement

Answer Disagreement is used as a baseline detection method.

It measures the degree of variation among the model's sampled answers for a question. The baseline provides a comparison for evaluating whether semantic clustering provides an advantage over a more straightforward disagreement-based approach.

The disagreement scores are evaluated against the same manually audited correctness labels as Semantic Entropy.

## 6. SelfCheck NLI Adaptation

We implement an additional contradiction-based detector inspired by the SelfCheckGPT framework.

### 6.1 NLI model

The detector uses the `potsawee/deberta-v3-large-mnli` model to evaluate Natural Language Inference relationships.

### 6.2 Detection procedure

For an evaluated answer, the other sampled answers associated with the same question are used as premises, while the evaluated answer is treated as the hypothesis.

The NLI model estimates contradiction between the sampled answers and the evaluated answer. The contradiction scores are aggregated to produce a detector score.

Higher aggregated contradiction scores indicate greater potential inconsistency with the other sampled responses.

### 6.3 Scope

This method is an adaptation of the SelfCheckGPT concept using NLI-based contradiction scoring. It is not a complete reproduction of the original SelfCheckGPT system.

The evaluation is conducted locally using CPU inference.

## 7. Ground Truth and Evaluation

Generated answers are manually audited and assigned correctness labels.

| Label | Definition |
|---|---|
| Correct | The generated answer is factually correct |
| Incorrect | The generated answer is factually incorrect |

Incorrect answers are designated as the positive class.

The detector scores are evaluated using:

- **AUROC (Area Under the Receiver Operating Characteristic Curve):** Measures the ability to distinguish incorrect answers from correct answers across score thresholds.
- **Average Precision (AP):** Summarizes precision-recall performance, particularly useful when the class distribution is imbalanced.

All three detectors are evaluated against the same audited labels.

## 8. Results

The evaluation produced the following results:

| Detector | AUROC | Average Precision |
|---|---:|---:|
| Semantic Entropy | 0.6907 | 0.7223 |
| Answer Disagreement | 0.6759 | 0.6957 |
| SelfCheck NLI Adaptation | 0.8621 | 0.8721 |

The SelfCheck NLI adaptation achieved the strongest performance among the three evaluated approaches on this dataset.

Semantic Entropy performed slightly better than Answer Disagreement, indicating that semantic clustering may capture useful uncertainty information beyond the baseline disagreement measure.

## 9. Limitations

- The evaluation uses a subset of 175 TriviaQA questions and may not generalize to other datasets, domains, or models.
- Correctness labels were manually audited, and manual evaluation may introduce judgment-related limitations.
- Semantic Entropy is implemented as an embedding-based clustering adaptation rather than the original likelihood-based method.
- Answer Disagreement provides a baseline but may not capture the semantic nature of differences between answers.
- The SelfCheck NLI method is an adaptation rather than a full reproduction of SelfCheckGPT.
- All three methods are evaluated using answers generated by the same model, which limits conclusions about cross-model generalization.
- The results represent a specific experimental configuration, including the model, sampling temperature, number of samples, embedding model, and similarity threshold.

## 10. Conclusion

This experiment compares semantic uncertainty, answer disagreement, and an NLI-based contradiction detection adaptation for identifying incorrect LLM-generated answers.

Semantic Entropy outperformed Answer Disagreement in the evaluated subset, while the SelfCheck NLI adaptation achieved the strongest AUROC and Average Precision.

These findings suggest that disagreement among sampled answers and semantic uncertainty can provide useful signals for hallucination detection, while contradiction-based approaches may offer additional detection capabilities. Further evaluation across larger datasets, different LLMs, and additional hallucination detection approaches is necessary to assess generalizability.

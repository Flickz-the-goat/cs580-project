# Experiment Methodology

## 1. Dataset

The experiment uses 175 questions selected from TriviaQA to evaluate hallucination detection in Large Language Model (LLM) responses.

Each question was queried 10 times using stochastic generation, resulting in 1,750 generated answers. Question-level factual correctness labels were manually verified and used as ground truth for detector evaluation.

- Total questions: 175
- Total generated answers: 1,750
- Correctly labeled questions: 80
- Incorrectly labeled questions: 95

## 2. Model and Generation

The experiment used Qwen3.5 0.8B, running locally through Ollama.

Generation settings:

- Model: Qwen3.5 0.8B
- Inference framework: Ollama
- Temperature: 0.7
- Samples per question: 10

Stochastic generation was used to encourage variation across multiple responses to the same question.

## 3. Semantic Entropy

Semantic Entropy was estimated by grouping generated answers into semantic clusters using embedding similarity.

The `nomic-embed-text:latest` embedding model was used to represent generated answers as vectors. Answers were grouped using a similarity threshold of 0.75.

The entropy of the resulting semantic cluster distribution was calculated using Shannon entropy:

\[
H=-\sum_{i=1}^{k}p_i\log_2(p_i)
\]

where \(p_i\) represents the proportion of generated answers belonging to semantic cluster \(i\), and \(k\) is the number of semantic clusters.

Higher semantic entropy indicates greater variation in the distribution of semantically distinct answers.

This implementation is an embedding-based adaptation of semantic entropy rather than the original probability-based formulation.

## 4. Baseline: Answer Disagreement

Answer Disagreement serves as a self-consistency-based baseline calculated from the same semantic clusters.

The disagreement score is defined as:

\[
D=1-\frac{n_{\text{largest}}}{N}
\]

where \(n_{\text{largest}}\) is the number of answers in the largest semantic cluster and \(N\) is the total number of generated answers.

The score measures the proportion of answers that do not belong to the largest cluster. Higher disagreement indicates that fewer answers agree with the dominant semantic cluster.

Both detectors use the same generated responses and semantic clusters, allowing a paired comparison.

## 5. Ground-Truth Labels

Each question was manually reviewed and assigned a factual correctness label. These question-level labels were used as ground truth for detector evaluation.

The evaluation treats incorrect answers as the positive class for hallucination detection.

- Incorrect: positive class (1)
- Correct: negative class (0)

The final dataset contains 95 incorrect questions and 80 correct questions.

## 6. Evaluation Metrics

The detectors were evaluated using:

- ROC-AUC: Measures the ability to distinguish incorrect from correct answers across score thresholds.
- Average Precision (AP): Summarizes precision-recall performance across thresholds.
- Precision, Recall, F1-score, Accuracy, and Balanced Accuracy: Evaluated at a fixed score threshold of 0.5 for exploratory threshold-based analysis.

Two thousand bootstrap iterations were used to estimate 95% percentile confidence intervals for the detector metrics and the paired differences between the detectors. Each bootstrap iteration sampled questions with replacement, using the same sampled question indices for both detectors. Resamples containing only one class were excluded from metric calculations.

The bootstrap procedure used a random seed of 42.

## 7. Experimental Comparison

Semantic Entropy and Answer Disagreement were evaluated on the same 175-question dataset.

The comparison examines whether semantic uncertainty provides a better signal for detecting incorrect answers than a self-consistency-based disagreement baseline.

The experiment also examines the relationship between detector scores and their performance under a fixed threshold.

# Experiment Methodology

## 1. Dataset

The experiment uses 175 questions selected from TriviaQA to evaluate hallucination detection in Large Language Model (LLM) responses.

Each question was queried 10 times using stochastic generation, resulting in 1,750 generated answers. Questions were manually audited and labeled based on the factual correctness of the generated answers.

- Total questions: 175
- Total generated answers: 1,750
- Correctly answered questions: 80
- Incorrectly answered questions: 95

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

The entropy of the resulting semantic cluster distribution was used as a measure of uncertainty. Higher semantic entropy indicates greater variation in the semantic content of generated answers.

This implementation is an embedding-based adaptation of semantic entropy rather than the original probability-based formulation.

## 4. Baseline: Answer Disagreement

Answer Disagreement serves as a self-consistency-based baseline.

The baseline measures disagreement among the 10 generated answers using the semantic cluster distribution. Greater disagreement among generated answers indicates higher uncertainty.

Both detectors use the same generated responses, allowing a paired comparison.

## 5. Ground-Truth Labels

Each question was manually reviewed and labeled according to the factual correctness of its generated answers.

The evaluation treats incorrect answers as the positive class for hallucination detection.

- Incorrect: positive class (1)
- Correct: negative class (0)

The final dataset contains 95 incorrect questions and 80 correct questions.

## 6. Evaluation Metrics

The detectors were evaluated using:

- ROC-AUC: Measures the ability to distinguish incorrect from correct answers across score thresholds.
- Average Precision (AP): Measures precision-recall performance, particularly relevant when class distributions are unequal.
- Precision, Recall, F1-score, Accuracy, and Balanced Accuracy: Evaluated at a score threshold of 0.5 for exploratory threshold-based analysis.

Two thousand paired bootstrap resamples were used to estimate 95% confidence intervals for the detector metrics and the differences between the detectors.

## 7. Experimental Comparison

Semantic Entropy and Answer Disagreement were evaluated on the same 175-question dataset.

The comparison examines whether semantic uncertainty provides a better signal for detecting incorrect answers than a self-consistency-based disagreement baseline.

The experiment also examines the relationship between the detector scores and their performance under a fixed threshold.

# Experiment Methodology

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

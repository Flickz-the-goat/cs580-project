# Detecting Incorrect LLM Answers with Semantic Entropy, Disagreement, and Natural Language Inference

Anirudh Sharma and Harshita Lnu · CS 580

## Abstract

A language model can answer a factual question fluently while giving the wrong answer. We test whether repeated answers to the same question provide evidence that a primary answer is incorrect. The experiment uses 175 TriviaQA questions and one primary answer per question from Qwen3.5 0.8B. We generate ten additional responses per question at temperature 0.7, yielding 1,750 stochastic samples. A manual audit labels 95 primary answers incorrect and 80 correct. Our embedding-based Semantic Entropy detector measures the spread of sampled answers over semantic clusters. Answer Disagreement uses the same clusters and measures the fraction of samples outside the largest cluster. A SelfCheckGPT-inspired natural language inference detector measures how strongly the samples contradict the primary answer. We compare the three detectors using the area under the receiver operating characteristic curve (AUROC), average precision (AP), and 5,000 paired bootstrap resamples of questions. The contradiction detector achieved the highest AUROC (0.862) and AP (0.872), followed by Semantic Entropy (0.691 and 0.722) and Answer Disagreement (0.676 and 0.696). The paired 95% bootstrap intervals for the contradiction detector’s gains over both alternatives excluded zero on both metrics. Semantic Entropy showed a smaller gain over Answer Disagreement, with clearer evidence for AP. In this evaluation, comparing samples directly with the primary answer provided the strongest signal for ranking incorrect answers.

## 1. Introduction and Related Work

When a large language model (LLM) answers a factual question without retrieved context, its fluency offers little evidence of correctness. Sampling the model repeatedly offers a way to estimate error risk using generated text alone. We study incorrect primary answers in open-domain question answering and ask how well semantic uncertainty ranks these errors compared with two consistency signals. This definition covers factual errors in the evaluated answer, including errors that the model may repeat consistently.

Farquhar et al. [1] estimate uncertainty over answer meanings to detect confabulations. Their work motivates our discrete entropy estimator, which uses empirical cluster frequencies and approximates semantic equivalence through embedding similarity. We compute Answer Disagreement on the same clusters to isolate the value of considering the full cluster distribution beyond its largest group. Manakul et al. [2] introduced SelfCheckGPT, which uses repeated generations to assess factual consistency in generated passages. We adapt its natural language inference (NLI) approach to compare each sample with a whole primary answer.

TriviaQA [3] provides factual questions and reference answer aliases for our evaluation. HaluEval [4] offers a broader hallucination benchmark with generated and human-annotated examples. In retrieval-augmented generation (RAG), RAGTruth [5] provides annotations of unsupported content, and LettuceDetect [6] uses the retrieved context to identify unsupported spans. The present experiment supplies detectors with outputs from the generating model and uses reference answers and source evidence during the audit.

## 2. Technical Approach

### 2.1 Data and correctness audit

We used Qwen3.5 0.8B through Ollama to generate a primary answer for each candidate from the no-context TriviaQA validation split. The candidate selection script excludes pilot question IDs and shuffles the remaining questions with seed 580 before selecting 700. The audit shortlist retains 75 exact-match candidates and samples 100 non-matches. The final audit checks whether each primary answer answers the question correctly, using the reference aliases and recording source evidence and review notes. Eight non-matches were judged correct and three exact matches were judged incorrect. The final evaluation contains 80 correct and 95 incorrect primary answers. Each question contributes one observation and ten stochastic samples generated at temperature 0.7. Audit labels serve as ground truth, and incorrect answers are the positive class. [Candidate selection](scripts/select_expansion_candidates.py) · [Audit shortlist procedure](scripts/create_expansion_audit_shortlist.py) · [Verified audit](data/audit/expansion_manually_verified.csv)

### 2.2 Semantic Entropy and Answer Disagreement

For each question, we embed the ten sampled answers using `nomic-embed-text` and normalize each embedding to unit length. We construct an undirected graph with an edge between two answers when their cosine similarity is at least 0.75. Its connected components define the clusters. Two responses can therefore share a cluster through an intermediate answer even when their direct similarity falls below the cutoff. With $m=10$ samples and $K$ clusters, let $p_k=|C_k|/m$ denote the empirical frequency of cluster $C_k$. We compute

$$
H=-\sum_{k=1}^K p_k\log_2 p_k, \qquad
D=1-\max_{1\le k\le K}p_k.
$$

Semantic Entropy $H$ measures dispersion in bits, and Answer Disagreement $D$ measures how often the samples fall outside the dominant cluster. Cluster sizes of $(6,4)$ and $(6,1,1,1,1)$ both yield $D=0.4$, but their entropies are approximately $0.97$ and $1.77$ bits, respectively. Both scores describe variability among the samples associated with the question. [Clustering and scoring implementation](src/entropy/calculate_expansion_scores.py)

### 2.3 SelfCheck NLI adaptation

For primary answer $a_0$ and stochastic samples $a_1,\ldots,a_m$, we use `potsawee/deberta-v3-large-mnli` to score each sample as the premise and $a_0$ as the hypothesis. The detector averages the estimated contradiction probabilities across pairs.

$$
S_{\mathrm{NLI}}(a_0)=\frac{1}{m}\sum_{i=1}^m
P_{\mathrm{NLI}}(\text{contradiction}\mid a_i, a_0).
$$

This approach uses answer-level comparisons and runs locally on a CPU. Higher scores indicate that the primary answer conflicts with more of the sampled evidence, or conflicts more strongly with it. [Experiment methodology](docs/experiment_methodology.md#6-selfcheck-nli-adaptation) · [Recorded pairwise scores](results/selfcheck_nli/scores.csv)

### 2.4 Evaluation and results

All detectors rank the same 175 audited primary answers, with higher scores indicating greater risk. AUROC is the probability that a randomly selected incorrect answer outranks a randomly selected correct answer, counting ties as half. AP averages precision across score thresholds, weighting each precision by the increase in recall. The positive prevalence of $95/175=0.543$ provides a reference for AP.

We drew 5,000 bootstrap replicates by sampling 175 question rows with replacement. In each replicate, all detectors used the same rows, preserving pairing. The 2.5th and 97.5th percentiles of the resulting distributions give the reported 95% intervals. The comparison uses held scores and labels from the same audited set for all detectors. [Bootstrap implementation](src/analysis/selfcheck_nli_comparison/compare_detectors.py)

**Table 1. Detector performance with percentile bootstrap intervals.**

| Detector | AUROC (95% CI) | AP (95% CI) |
|---|---:|---:|
| Semantic Entropy | 0.6907 [0.6131, 0.7661] | 0.7223 [0.6290, 0.8111] |
| Answer Disagreement | 0.6759 [0.5967, 0.7522] | 0.6957 [0.6051, 0.7881] |
| SelfCheck NLI adaptation | **0.8621** [0.8059, 0.9132] | **0.8721** [0.7973, 0.9355] |

[Final detector metrics](results/selfcheck_nli_comparison/final_detector_comparison.csv)

![Paired AUROC differences for the three detector comparisons with 95% bootstrap intervals](results/selfcheck_nli_comparison/figures/paired_auroc_differences.png)

*Figure 1. Paired AUROC differences. The vertical line marks zero. The interval for Semantic Entropy versus Answer Disagreement crosses zero.*

SelfCheck NLI led Semantic Entropy by an average of 0.171 AUROC across bootstrap replicates (95% CI [0.103, 0.244]) and 0.149 AP ([0.064, 0.234]). Its gains over Answer Disagreement were 0.186 AUROC ([0.114, 0.261]) and 0.175 AP ([0.088, 0.259]). The difference between the two cluster-based scores was smaller. Semantic Entropy gained 0.015 AUROC ([−0.004, 0.033]) and 0.027 AP ([0.003, 0.052]) over Answer Disagreement. The latter result suggests that the distribution of minority clusters contributes some information for ranking errors. [Paired bootstrap results](results/selfcheck_nli_comparison/paired_bootstrap_differences.csv)

### 2.5 Interpretation and limitations

The largest differences favor the detector that compares samples directly with the primary answer. Because that detector also uses a different text model and relation score, the comparison measures the performance of the complete detectors. A controlled comparison would be needed to isolate the effect of using the primary answer. All three scores can be low when the model repeats a wrong answer consistently. Conversely, a correct primary answer can receive a high contradiction score if many samples are wrong. Embedding similarity can also put different factual claims in a single cluster when the claims share wording or a topic.

The exact-match screening procedure affects the composition of the audited set, so the observed error prevalence and AP apply to that set. The bootstrap estimates sampling variability within the evaluation and does not account for changes in the generator, domain, clustering threshold, or audit judgments. All three detectors require repeated generations, and the NLI adaptation adds ten model comparisons per question. This study measured ranking quality without benchmarking latency or selecting an operational threshold.

### 2.6 Team contributions

**Anirudh Sharma.** Anirudh built the initial pilot pipeline. He wrote the data-loading code that pulled 50 random questions from the TriviaQA validation split, and the generation code that queried Qwen3.5 0.8B through Ollama. For each question the pilot produced one primary answer and ten sampled answers, which gave the team its first set of outputs to test the detectors on. This pilot also exposed the class imbalance (only a few correct answers out of 50) that led the team to expand to the 175-question evaluation set.

**Harshita Lnu.** Harshita expanded the evaluation from the 50-question pilot to a balanced set of 175 questions. She selected 700 candidate TriviaQA questions, generated a primary answer for each, screened them against the reference aliases, and verified the shortlisted answers to produce the 80 correct and 95 incorrect labels. She generated the ten stochastic samples per question and ran the three detectors: embedding-based Semantic Entropy, Answer Disagreement, and the SelfCheck NLI adaptation. She also ran the AUROC, average precision, and 5,000-replicate paired bootstrap analyses, produced the comparison figures, and maintained the experiment documentation.

### 2.7 Individual reflections

**Anirudh Sharma.** I set up the pilot: loading 50 TriviaQA questions and generating a primary answer and ten sampled answers for each with Qwen3.5 0.8B through Ollama. Getting the model to run locally and produce saved outputs went well, and it gave the team something concrete to build the detectors on. The main weakness was the sample itself. Fifty questions was too small, and most of the answers were incorrect, so the detectors could not be compared reliably. That is why we expanded the dataset afterward. I also did not record the prompt, temperature settings, and model version with each run, which made it harder to trace differences between runs. With more time, I would log those settings with every run, compare different sampling temperatures and numbers of samples, and test whether the pilot's results hold on a larger set.

**Harshita Lnu.** I ran the analysis for Semantic Entropy, Answer Disagreement, and the SelfCheck NLI adaptation, and I'm happy with how it turned out. The first problem was the pilot set. It had only 50 questions, and just 7 of the primary answers were correct, so the classes were too imbalanced to compare the detectors reliably. To fix this, I drew about 700 new candidate questions from TriviaQA and generated a primary answer for each. I screened them by matching answers against the reference aliases, kept all the matches, and added a random sample of non-matches. I then verified those answers by hand and ended up with 175 questions: 80 correct and 95 incorrect. That gave a much more balanced set and was a good base for the paired bootstrap comparison. The stratified sampling also means the error rate in my evaluation set is lower than the model's true error rate, so I report the metrics for this set only. With more time, I would have a second person check the labels independently and would also try to increase the dataset size and measure how often we agree. I would also test how sensitive the results are to the 0.75 clustering threshold, and repeat the experiment on a larger random sample and with more than one model.

## 3. Conclusions

Repeated generations can help prioritize incorrect factual answers for review. On this audited TriviaQA subset, the SelfCheck NLI adaptation achieved the strongest ranking performance. Semantic Entropy improved AP modestly over dominant-cluster disagreement, while its AUROC gain was less certain. These findings motivate comparing the primary answer directly with sampled alternatives when the goal is to flag that specific answer. Future work should repeat the experiment on a randomly sampled held-out set with additional generators, measure the cost of varying the number of samples, and test whether retrieved evidence catches wrong answers that the generator repeats consistently.

## References

1. Farquhar, S., Kossen, J., Kuhn, L., & Gal, Y. (2024). Detecting hallucinations in large language models using semantic entropy. *Nature*, 630, 625–630. [Article](https://www.nature.com/articles/s41586-024-07421-0)
2. Manakul, P., Liusie, A., & Gales, M. J. F. (2023). SelfCheckGPT: Zero-resource black-box hallucination detection for generative large language models. *EMNLP*. [Paper](https://aclanthology.org/2023.emnlp-main.557/)
3. Joshi, M., Choi, E., Weld, D. S., & Zettlemoyer, L. (2017). TriviaQA: A large scale distantly supervised challenge dataset for reading comprehension. *ACL*. [Paper](https://aclanthology.org/P17-1147/)
4. Li, J., Cheng, X., Zhao, W. X., Nie, J.-Y., & Wen, J.-R. (2023). HaluEval: A large-scale hallucination evaluation benchmark for large language models. *EMNLP*. [Paper](https://arxiv.org/abs/2305.11747)
5. Niu, C., Wu, Y., Zhu, J., Xu, S., Shum, K., Zhong, R., Song, J., & Zhang, T. (2024). RAGTruth: A hallucination corpus for developing trustworthy retrieval-augmented language models. [Paper](https://arxiv.org/abs/2401.00396)
6. Kovács, Á., & Recski, G. (2025). LettuceDetect: A hallucination detection framework for RAG applications. [Preprint](https://arxiv.org/abs/2502.17125)

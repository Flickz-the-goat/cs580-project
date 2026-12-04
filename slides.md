# Hallucination Detection in Large Language Models

CS 580 slideshow outline · Anirudh Sharma and Harshita Lnu  
**10 slides · 9:00 planned speaking time · 1:00 buffer**

Use a 16:9 layout. The left and right directions below refer to the audience’s view. Keep figure labels and confidence intervals visible. Put source links in the speaker notes.

## 1. Hallucination Detection in Large Language Models · 0:30 (0:00–0:30)

**On slide**

- Anirudh Sharma and Harshita Lnu · CS 580
- Can repeated answers reveal when a language model gets a fact wrong?

**Layout** — Center the title and subtitle.

**Speaker notes** — A fluent answer can still be wrong. We tested whether repeatedly asking the same factual question gives us a way to flag an incorrect primary answer.

## 2. Research question · 0:55 (0:30–1:25)

**On slide**

> How effectively can semantic uncertainty identify incorrect LLM-generated answers compared with traditional self-consistency-based detection methods?

**Layout** — Put the question on the left and two prompts on the right: **How much do sampled meanings vary?** and **Do the samples contradict the primary answer?**

**Speaker notes** — Semantic uncertainty groups answers by meaning so that paraphrases count together. We compared it with a simple disagreement score and a contradiction detector inspired by SelfCheckGPT. The proposal also reviewed LettuceDetect as a context-grounded method for RAG. The experiment focused on open-domain factual question answering and evaluated the three sample-based detectors. [Project proposal](project_proposal.md)

## 3. Data, generation, and manual audit · 1:10 (1:25–2:35)

**On slide**

1. Select **175 TriviaQA questions**.
2. Generate **one primary answer and 10 stochastic answers per question** with Qwen3.5 0.8B in Ollama. Use temperature **0.7** for the stochastic samples.
3. Manually audit the primary answers to obtain **80 correct** and **95 incorrect**.
4. Score each question with all three detectors and evaluate the scores against the same audit labels.

**Layout** — Show four steps left to right. Place **1,750 stochastic answers** below generation and **Incorrect = positive class** below the audit.

**Speaker notes** — Each row of the evaluation corresponds to a question and its primary answer. The ten samples supply evidence for the detectors. The manual labels supply ground truth for evaluation. [Experiment methodology](docs/experiment_methodology.md)

## 4. The three detector scores · 1:25 (2:35–4:00)

**On slide and layout**

| Left | Center | Right |
| --- | --- | --- |
| **Semantic Entropy** | **Answer Disagreement** | **SelfCheck NLI adaptation** |
| Embed the ten samples with `nomic-embed-text`, cluster at cosine similarity ≥ 0.75, and compute entropy over cluster frequencies. | Take the fraction of samples outside the largest semantic cluster. | Score how strongly each sampled answer contradicts the primary answer using natural language inference (NLI), then aggregate the scores. |

**Speaker notes** — Semantic Entropy considers the whole distribution. Answer Disagreement uses the size of the largest cluster. If six samples fall in the largest cluster, disagreement is 0.4 whether the other four belong to one cluster or several. Entropy can distinguish those cases. The NLI adaptation evaluates the primary answer directly, using each sample as a premise and the primary answer as a hypothesis. Higher scores flag greater risk in all three methods. [Scoring implementation](src/entropy/calculate_expansion_scores.py), [SelfCheck NLI methodology](docs/experiment_methodology.md#6-selfcheck-nli-adaptation)

## 5. Which detector performed best? · 1:10 (4:00–5:10)

**On slide**

- **AUROC measures ranking.** A higher score means the detector more often ranks an incorrect answer as riskier than a correct answer.
- **Average Precision measures how well flags identify errors.** It summarizes how many flagged answers are actually wrong and how many of the wrong answers the detector catches as the threshold changes.
- **SelfCheck NLI scored highest on both metrics**, reaching **0.862 AUROC** and **0.872 Average Precision**.

**Layout** — Put the [AUROC comparison](results/selfcheck_nli_comparison/figures/auroc_comparison.png) on the left and the [Average Precision comparison](results/selfcheck_nli_comparison/figures/ap_comparison.png) on the right. Label the error bars as 95% bootstrap confidence intervals.

**Speaker notes**

- We want the detector to put wrong answers near the top of its risk ranking so they are easier to find.
- Both charts tell the same story. SelfCheck NLI leads, and Semantic Entropy is slightly ahead of Answer Disagreement. [Final detector metrics](results/selfcheck_nli_comparison/final_detector_comparison.csv)

## 6. How certain are the performance gaps? · 1:10 (5:10–6:20)

**On slide**

- **We resampled the questions 5,000 times.** In each round, all three detectors 
were compared using the same set of resampled questions.
- **Zero means no difference.** If a 95% confidence interval crosses zero, 
the data leave room for either detector to lead.
- **SelfCheck NLI led both alternatives on both metrics.** All four intervals 
for its performance gains stayed above zero.

**Layout** — Put the
[paired AUROC differences](results/selfcheck_nli_comparison/figures/paired_auroc_differences.png) on the left and the [paired Average Precision differences](results/selfcheck_nli_comparison/figures/paired_ap_differences.png)
on the right. Label the dashed line as zero difference.

**Speaker notes**

- Each dot shows an estimated score difference between two detectors. The line through it shows the range of differences supported by the resampling analysis.
- Compared with Semantic Entropy, SelfCheck NLI gained about **0.171 AUROC** and **0.149 Average Precision**. [Paired bootstrap results](results/selfcheck_nli_comparison/paired_bootstrap_differences.csv)

## 7. Did grouping answers by meaning help? · 0:45 (6:20–7:05)

**On slide**

- **Answer Disagreement** counts the share of samples outside the largest group of answers
with the same meaning.
- **Semantic Entropy** also accounts for how those remaining answers are spread across 
different meanings.
- **The gain was small.** Semantic Entropy gained **0.015 AUROC** and 
**0.027 Average Precision**. Only the Average Precision interval stayed above zero.

**Layout** — Highlight the Semantic Entropy versus Answer Disagreement row in each 
plot from slide 6.

**Speaker notes**

- Imagine six of ten samples give the same answer. Answer Disagreement is 0.4 whether the other four agree with one another or give four different answers. Semantic Entropy assigns more uncertainty when those four answers all differ.
- The AUROC interval was **[−0.004, 0.033]**, and the Average Precision interval was **[0.003, 0.052]**. That is clearer evidence of a small gain in Average Precision. [Paired bootstrap results](results/selfcheck_nli_comparison/paired_bootstrap_differences.csv)

## 8. When can repeated answers mislead us? · 0:40 (7:05–7:45)

**On slide**

- A model can give the same incorrect answer in its primary response and in all ten samples.
- When that happens, the samples can look consistent and offer little evidence that the primary answer is wrong.

**Layout** — Show the primary answer and several repeated answers next to the verified correct answer.

**Speaker notes**

- For example, imagine the model answers “Sydney” every time it is asked for the capital of Australia. The samples agree, and none contradicts the primary answer, even though the capital is Canberra. [Final report](docs/final_report.md#73-limitations)

## 9. How far do these results apply? · 0:35 (7:45–8:20)

**On slide**

- We tested **one model**, Qwen3.5 0.8B, on **175 TriviaQA questions**. Other models or tasks could produce different rankings.
- Our Semantic Entropy score used an embedding similarity cutoff to group answers. Our SelfCheck score used a contradiction-based adaptation of SelfCheckGPT.

**Speaker notes**

- Treat the ranking as evidence for this set of factual questions and these implementations. A follow-up could repeat the same comparison with other models and datasets to see how often the ranking holds. [Final report](docs/final_report.md#73-limitations)

## 10. What should we take away? · 0:40 (8:20–9:00)

**On slide**

- **Semantic uncertainty helped modestly.** Looking at how samples spread across meanings improved Average Precision over counting disagreement alone.
- **Contradiction was the strongest signal in this experiment.** Checking whether samples contradicted the primary answer gave the best AUROC and Average Precision.

**Speaker notes**

- The answer to our research question is a qualified yes. Grouping answers by meaning gave a small improvement over the simpler baseline, with clearer evidence in Average Precision.
- The largest gain came from comparing each sample directly with the answer we wanted to check. [Final results](results/selfcheck_nli_comparison/comparison_summary.json)

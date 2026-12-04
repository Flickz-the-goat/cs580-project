Hallucination Detection in Large Language Models
Team Members:  Anirudh Sharma (G01424447), Harshita Lnu (G01388018)

Introduction and Problem Statement
Large Language Models have demonstrated remarkable capabilities in natural language processing, question answering, and text generation. However, a major limitation of these models is their tendency to generate hallucinations,  information that is factually incorrect, fabricated, or unsupported by available evidence. These hallucinations often appear in fluent and convincing responses, making them difficult for users to identify. This problem raises concerns about the reliability of LLMs in applications such as healthcare, education, scientific research, and automated decision-making, where mistakes come with consequences.
Recent research has introduced several approaches to identifying hallucinations without requiring extensive retraining of language models. One approach is semantic entropy, introduced by Farquhar et al. (2024) in the Nature paper Detecting Hallucinations in Large Language Models Using Semantic Entropy. Rather than measuring uncertainty over individual words, this method measures uncertainty over the meanings of multiple generated answers.
Our project will investigate how semantic entropy can identify unreliable LLM responses and compare its effectiveness with other hallucination-detection techniques. The central research question is:
How effectively can semantic uncertainty identify incorrect LLM-generated answers compared with traditional self-consistency-based detection methods?

Methods and Related Work
Our research will focus on three published approaches.
Semantic Entropy (Farquhar et al., 2024): This approach generates multiple responses to the same question and groups semantically equivalent answers into clusters. It then estimates the probability distribution over these clusters and calculates semantic entropy. High entropy indicates uncertainty across different possible meanings, suggesting a greater likelihood of an unreliable answer. The method is particularly useful for detecting confabulations, where an LLM generates incorrect information due to uncertainty.
SelfCheckGPT (Manakul et al., 2023): SelfCheckGPT detects hallucinations by examining inconsistencies between multiple independently generated responses. If the model repeatedly generates contradictory information, the original response is more likely to contain hallucinations. Unlike semantic entropy, SelfCheckGPT uses consistency measures such as natural language inference to assess factual agreement between generated passages.
LettuceDetect (Kovács and Recski, 2025): LettuceDetect uses a transformer-based token-classification model to identify unsupported information in RAG systems. It examines the relationship between the source context, user question, and generated answer to identify hallucinated text. Its published results demonstrate competitive hallucination-detection performance with substantially smaller models than many LLM-based detectors.
These methods provide different perspectives on hallucination detection: semantic uncertainty, response consistency, and evidence-based verification.


Sources
Semantic Entropy 
Farquhar, S., Kossen, J., Kuhn, L., & Gal, Y. (2024). Detecting hallucinations in large language models using semantic entropy. Nature, 630, 625–630.
Research paper: https://www.nature.com/articles/s41586-024-07421-0
Official implementation: https://github.com/jlko/semantic_uncertainty
SelfCheckGPT 
Manakul, P., Liusie, A., & Gales, M. J. F. (2023). SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models. Proceedings of EMNLP 2023.
Research paper: https://arxiv.org/abs/2303.08896
Official implementation: https://github.com/potsawee/selfcheckgpt
 LettuceDetect
Kovács, Á., & Recski, G. (2025). LettuceDetect: A Hallucination Detection Framework for RAG Applications.
Research paper: https://arxiv.org/abs/2502.17125
Official implementation: https://github.com/KRLabsOrg/LettuceDetect
Published benchmarks: https://krlabsorg.github.io/LettuceDetect/benchmarks/

Public Datasets and Additional References
RAGTruth
Wu, Y., et al. (2024). RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models.
Research paper: https://arxiv.org/abs/2401.00396
Dataset and code: https://github.com/ParticleMedia/RAGTruth
HaluEval 
Li, J., et al. (2023). HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models.
Research paper: https://arxiv.org/abs/2305.11747
Dataset and code: https://github.com/RUCAIBox/HaluEval
Vectara Hallucination Leaderboard — Published Model Comparisons
Repository: https://github.com/vectara/hallucination-leaderboard
TriviaQA — Question-Answering Evaluation Dataset
Research paper: https://arxiv.org/abs/1705.03551
Dataset: https://huggingface.co/datasets/mandarjoshi/trivia_qa
SQuAD — Question-Answering Evaluation Dataset
Dataset: https://rajpurkar.github.io/SQuAD-explorer/
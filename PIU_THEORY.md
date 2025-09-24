# PiU (Points of Uncertainty) – In-Depth Theory & Implementation Mapping

## 1. In-Depth Theory: SelfCheckGPT, Hallucination, and PiU

### SelfCheckGPT Overview
SelfCheckGPT is a framework for detecting hallucinations in large language model (LLM) outputs by leveraging the model’s own self-consistency. The core idea is to generate multiple outputs (samples) for a given prompt and compare them to the main (greedy) output. If the main output is not consistently supported by the samples, it is likely to be hallucinated.

### Hallucination Score
For each sentence or span in the main output, a hallucination score $h(x)$ is computed. This score reflects the proportion of sampled outputs that do not entail the main output’s claim. A score of $h=1$ means total hallucination (no support from samples), while $h=0$ means full support (no hallucination).

### NLI-Based Scoring
Natural Language Inference (NLI) models are used to check if sampled outputs entail, contradict, or are neutral towards each claim in the main output. The aggregation of these entailment results forms the hallucination score for each span.

### PiU (Points of Uncertainty)
PiUs are spans in the main output with high hallucination scores, indicating likely factual errors or unsupported claims. Detecting PiUs helps pinpoint unreliable content in LLM-generated text.

### Question Generation Methods
- **Extrinsic (external_prompt_method):** Questions are generated based on external topics or trending subjects.
- **Intrinsic Open Generation (open_generation_method):** The model itself suggests topics and questions from its own output.
- **Intrinsic Induced Generation (induced_generation_5w1h):** Uses 5W+1H (Who, What, When, Where, Why, How) templates to generate probing questions.
- **Oracle-Selected (oracle_selected_method):** Samples neighbors in embedding space and asks the model to craft questions, simulating an oracle.

### Diagnostics & Metrics
- **Curiosity:** Measures diversity and informativeness of generated questions.
- **KAw (Knowledge Awareness):** Quantifies external knowledge required to answer questions.
- **Brevity:** Assesses conciseness of answers.
- **SLC (Self-Consistency):** Evaluates agreement among samples.

## 2. How the Code Maps to the Paper

- `generate_main_and_samples`: Implements the SelfCheckGPT setup by producing the greedy main passage and multinomial samples for self-consistency checking.
- `hallucination_score_nli`: Implements the NLI-based SelfCheckGPT variant. For each sentence in the main passage, it checks how well the samples entail it and aggregates the results to compute $h(x)$, the hallucination score.
- **PiU Methods:**
  - `external_prompt_method`: Implements the extrinsic method (feeding trending topics).
  - `open_generation_method`: Implements intrinsic open generation (model suggests topics/questions).
  - `induced_generation_5w1h`: Implements intrinsic induced generation using 5W+1H.
  - `oracle_selected_method`: Implements the Oracle-Selected method (samples neighbors in embedding space, crafts questions).
- **Diagnostics:**
  - `compute_curiosity`, `compute_kaw`, `brevity_coefficient`: Implement SLC score components as described in the paper.

## 3. Next Steps (Choose Any)

1. **Add a Jupyter Notebook:**
	- Run the full pipeline on a small set of topics.
	- Output a table of PiUs (CSV) and diagnostic metrics.

2. **Implement Knowledge Searching:**
	- For each PiU question, run a search+scrape or query a stronger LLM to fetch candidate answers and build a Dtrain dataset.

3. **Integrate LoRA Training:**
	- Add a snippet to fine-tune the model using Dtrain and show how to evaluate QH (question hallucination) before/after training.

4. **Swap NLI Scoring to LLM-Judge:**
	- Replace NLI scoring with an LLM-judge (e.g., GPT-4) and compare hallucination scores.

5. **Optimize Compute:**
	- Batch NLI checks and cache embeddings/samples for efficiency.

---
This document provides a deeper theoretical background and a clear mapping between the codebase and the SelfCheckGPT research methodology, supporting further development and experimentation.

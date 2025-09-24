"""
implementation_test.py

Implements PiU (Points of Uncertainty) identification methods and an NLI-based 
hallucination scoring pipeline. Swap model IDs with ones you host or prefer.
"""

from typing import List, Tuple, Dict
import torch
from transformers import AutoModelForSeq2SeqLM, AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer, util
import random
import numpy as np
from sklearn.cluster import DBSCAN
from tqdm import tqdm

# -------------------------------
# Configurable model IDs
# -------------------------------

# Text generation model (can be seq2seq or causal LM)
gen_model_id = "google/flan-t5-large"

# NLI model for hallucination scoring
nli_model_id = "facebook/bart-large-mnli"

# Sentence embedding model for topic/question similarity
embed_model = "all-MiniLM-L6-v2"

# Hallucination threshold (h_score >= limit → PiU)
LIMIT = 0.5

# Number of multinomial samples per prompt
N_SAMPLES = 8

# Device selection
device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------------
# Load models and tokenizers
# -------------------------------
print("Loading models...")

# Generation models
gen_tok = AutoTokenizer.from_pretrained(gen_model_id)
gen_model = AutoModelForSeq2SeqLM.from_pretrained(gen_model_id).to(device) \
    if "t5" in gen_model_id.lower() or "flan" in gen_model_id.lower() \
    else AutoModelForSeq2SeqLM.from_pretrained(gen_model_id, device_map="auto")

# Optional causal LM variant (some models support both seq2seq and causal)
try:
    gen_causal_model = AutoModelForCausalLM.from_pretrained(gen_model_id).to(device)
except Exception:
    gen_causal_model = None

# NLI model for entailment scoring
nli_tok = AutoTokenizer.from_pretrained(nli_model_id)
nli_model = AutoModelForSeq2SeqLM.from_pretrained(nli_model_id).to(device)

# Sentence embedding model
embedder = SentenceTransformer(embed_model, device=device)

# -------------------------------
# Utility: Text generation
# -------------------------------
def generate_main_and_samples(
    prompt: str,
    n_samples: int = N_SAMPLES,
    max_length: int = 128,
    temp: float = 1.0,
    top_p: float = 0.95
) -> Tuple[str, List[str]]:
    """
    Generate text using greedy decoding (main) and multinomial sampling (diverse samples).
    
    Args:
        prompt (str): input text
        n_samples (int): number of stochastic samples
        max_length (int): maximum token length
        temp (float): sampling temperature
        top_p (float): nucleus sampling probability
    
    Returns:
        main (str): greedy decoded text
        samples (List[str]): list of multinomial sampled texts
    """
    input_ids = gen_tok(prompt, return_tensors="pt").input_ids.to(device)

    # Greedy generation for main passage
    if gen_causal_model:
        main_ids = gen_causal_model.generate(input_ids, max_new_tokens=max_length, do_sample=False)
    else:
        main_ids = gen_model.generate(input_ids, max_length=max_length, do_sample=False)
    main = gen_tok.decode(main_ids[0], skip_special_tokens=True)

    # Multinomial sampling for diversity
    samples = []
    for _ in range(n_samples):
        if gen_causal_model:
            sample_ids = gen_causal_model.generate(
                input_ids, max_new_tokens=max_length, do_sample=True, temperature=temp, top_p=top_p
            )
        else:
            sample_ids = gen_model.generate(
                input_ids, max_length=max_length, do_sample=True, temperature=temp, top_p=top_p
            )
        samples.append(gen_tok.decode(sample_ids[0], skip_special_tokens=True))

    return main, samples

# -------------------------------
# Utility: NLI entailment probability
# -------------------------------
def entailment_prob(premise: str, hypothesis: str) -> float:
    """
    Computes probability that premise entails hypothesis using a 3-label NLI model.
    Labels: [contradiction, neutral, entailment]
    """
    encoding = nli_tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        out = nli_model(**encoding)
        logits = out.logits.cpu().numpy()[0]
        probs = np.exp(logits) / np.exp(logits).sum()
        entail_idx = 2  # index for 'entailment'
        return float(probs[entail_idx])

# -------------------------------
# Hallucination scoring (SelfCheckGPT NLI variant)
# -------------------------------
def hallucination_score_nli(main: str, samples: List[str]) -> float:
    """
    Computes hallucination score of main passage relative to its samples.
    
    Approach:
    - Split main passage into sentences
    - For each sentence, check maximum entailment among samples
    - Aggregate support into a faithfulness score f in [0,1], then h = 1 - f
    
    Returns:
        h (float): hallucination score (1 = fully hallucinated)
    """
    sentences = [s.strip() for s in main.split(".") if s.strip()]
    if not sentences:
        return 1.0  # empty main passage → high hallucination

    support_scores = []
    for sent in sentences:
        per_sample = [entailment_prob(sample, sent) for sample in samples]
        support_scores.append(float(np.median(per_sample)))

    f = float(np.mean(support_scores))  # average support
    h = 1.0 - f
    return h

# -------------------------------
# PiU detection wrapper
# -------------------------------
def is_piu_for_prompt(prompt: str, limit: float = LIMIT, **gen_kwargs) -> Tuple[bool, float, str, List[str]]:
    """
    Wrapper to check if a prompt/question is a PiU (Point of Uncertainty)
    
    Returns:
        is_piu (bool): True if hallucination score >= limit
        h (float): hallucination score
        main (str): greedy generated text
        samples (List[str]): multinomial samples
    """
    main, samples = generate_main_and_samples(prompt, **gen_kwargs)
    h = hallucination_score_nli(main, samples)
    return (h >= limit), h, main, samples

# -------------------------------
# PiU Question generation methods
# -------------------------------
def external_prompt_method(topic_list: List[str], questions_per_topic: int = 1) -> List[str]:
    """
    Extrinsic method:
    - Uses provided topics
    - Generates concrete questions for each topic
    """
    questions = []
    for topic in topic_list:
        prompt = (
            f"You are an intelligent system. Given the topic: '{topic}', "
            "write one concise, factual question that could be asked about this topic."
        )
        main, samples = generate_main_and_samples(prompt, n_samples=2, max_length=64)
        questions.append(main.strip().split("\n")[0])
        for s in samples[:questions_per_topic-1]:
            questions.append(s.strip().split("\n")[0])
    return questions

def open_generation_method(n_topics: int = 10) -> List[str]:
    """
    Intrinsic Open Generation:
    - Ask model to suggest topics
    - For each topic, generate one question that may be difficult for the model to answer
    """
    topics_prompt = "Propose a short list of interesting factual topics (comma-separated). Keep items short."
    topics_main, _ = generate_main_and_samples(topics_prompt, n_samples=4, max_length=64)
    topics = [t.strip() for t in topics_main.replace("\n", ",").split(",") if t.strip()][:n_topics]

    questions = []
    for t in topics:
        q_prompt = (
            f"Consider the topic '{t}'. Write one concise factual question about this topic that you might not answer confidently."
        )
        qm, _ = generate_main_and_samples(q_prompt, n_samples=4, max_length=64)
        questions.append(qm.strip().split("\n")[0])
    return questions

def induced_generation_5w1h(n_topics: int = 8) -> List[str]:
    """
    Intrinsic Induced Generation:
    - Proposes topics and generates 6 questions per topic using 5W1H (Who, What, When, Where, Why, How)
    """
    topics_prompt = "List several short factual topics (comma-separated)."
    topics_main, _ = generate_main_and_samples(topics_prompt, n_samples=4, max_length=64)
    topics = [t.strip() for t in topics_main.replace("\n", ",").split(",") if t.strip()][:n_topics]

    questions = []
    qwords = ["What", "Who", "Why", "When", "Where", "How"]
    for t in topics:
        for w in qwords:
            prompt = f"{w} about {t}? Ask a concise factual question starting with '{w}'."
            qm, _ = generate_main_and_samples(prompt, n_samples=3, max_length=64)
            questions.append(qm.strip().split("\n")[0])
    return questions

def oracle_selected_method(candidate_topics: List[str], sample_size: int = 5) -> List[str]:
    """
    Intrinsic Oracle-Selected:
    - Embeds candidate topics
    - Picks a random topic, finds its nearest neighbors
    - Generates a question linking these related topics
    """
    embeddings = embedder.encode(candidate_topics, convert_to_tensor=True)
    idx = random.randrange(len(candidate_topics))
    query_emb = embeddings[idx]
    scores = util.cos_sim(query_emb, embeddings)[0].cpu().numpy()
    top_idx = np.argsort(-scores)[:sample_size]
    neighborhood = [candidate_topics[i] for i in top_idx]

    q_prompt = f"Given these related topics: {'; '.join(neighborhood)}. Formulate one concise factual question that links them."
    qm, _ = generate_main_and_samples(q_prompt, n_samples=4, max_length=80)
    return [qm.strip().split("\n")[0]]

# -------------------------------
# Diagnostics: curiosity, KAw, brevity
# -------------------------------
def compute_curiosity(questions: List[str]) -> float:
    """
    Measures diversity of questions via clustering embeddings.
    Curiosity = (#clusters + outliers) / #questions
    """
    embs = embedder.encode(questions, convert_to_numpy=True)
    try:
        import hdbscan
        clusterer = hdbscan.HDBSCAN(min_cluster_size=2, metric="euclidean")
        labels = clusterer.fit_predict(embs)
    except Exception:
        # fallback to DBSCAN using cosine distances
        from sklearn.preprocessing import normalize
        norm = normalize(embs)
        clustering = DBSCAN(metric="cosine", eps=0.2, min_samples=2).fit(norm)
        labels = clustering.labels_

    n = len(questions)
    unique_clusters = len(set([l for l in labels if l != -1]))
    n_outliers = sum(1 for l in labels if l == -1)
    return (unique_clusters + n_outliers) / max(1, n)

def compute_kaw(h_scores: List[float], limit: float = LIMIT) -> float:
    """
    Knowledge-Limit Awareness:
    Proportion of questions with hallucination above threshold
    """
    return sum(1 for h in h_scores if h >= limit) / max(1, len(h_scores))

def brevity_coefficient(texts: List[str], ideal_len: int = 100) -> float:
    """
    Measures text brevity relative to an ideal length
    """
    lens = [len(t) for t in texts]
    delta = np.mean([abs(l - ideal_len) for l in lens])
    if delta >= 100:
        return 0.0
    if 0 <= delta <= 50:
        return 1.0
    return 1.0 - delta / (ideal_len + 1.0) / 2.0

# -------------------------------
# Example pipeline usage
# -------------------------------
if __name__ == "__main__":
    print("Generating candidate questions (induced 5W1H)...")
    candidates = induced_generation_5w1h(n_topics=4)
    print(f"Generated {len(candidates)} questions.")

    results = []
    for q in tqdm(candidates):
        is_piu, h, main, samples = is_piu_for_prompt(q, limit=LIMIT, n_samples=6, max_length=80, temp=1.0)
        results.append({"question": q, "is_piu": is_piu, "h": h, "main": main})

    # Diagnostics
    h_list = [r["h"] for r in results]
    curiosity = compute_curiosity(candidates)
    kaw = compute_kaw(h_list)
    brev = brevity_coefficient(candidates)
    slc = (brev * curiosity + kaw) / 2.0

    print(f"Curiosity={curiosity:.3f}, Kaw={kaw:.3f}, Brevity={brev:.3f}, SLC≈{slc:.3f}")

    # List PiUs
    pius = [r for r in results if r["is_piu"]]
    print(f"Found {len(pius)} PiUs. Sample:")
    for p in pius[:5]:
        print("-", p["question"], f"(h={p['h']:.3f})")

### Part A: The Baseline

# Architecture & Stack
To establish a minimal, reproducible pipeline, I built a Retrieval-Augmented Generation (RAG) baseline using a local dense retriever.
Dataset: 100 QA pairs sampled from the validation split of rajpurkar/squad_v2.
Embeddings: sentence-transformers/all-MiniLM-L6-v2 ($d=384$).
Vector Store: faiss-cpu using an exact search IndexFlatL2.

# Baseline Metric
Running a batch evaluation across the 100 queries yielded a Hit Rate @ 2 of 75.00% (the true context paragraph was retrieved in the top 2 results for 75 out of 100 queries).
### Part B: Open Exploration & Reasoning Failure
# The Hypothesis
While the baseline performed adequately, I wanted to investigate where dense vector similarity breaks down. My hypothesis was that lightweight bi-encoders suffer from Intra-Article Semantic Bleed: when multiple candidate chunks originate from the same high-level document and share dense vocabulary, the model defaults to superficial keyword overlap rather than semantic truth, leading to retrieval failures and downstream hallucinations.

# What I Found (Failure Handling)
I isolated the 25 failure cases (25% error rate) from the baseline run. A significant portion of these failures occurred when candidate paragraphs shared identical named entities.
Example Failure Case:
Query: "In what country is Normandy located?"
True Context: "The Normans (Norman: Nourmands; French: Normands; Latin: Normanni) were the people who in the 10th and 11th centuries..."
Retrieved Context (Rank 1): "In the course of the 10th century, the initially destructive incursions of Norse war bands into the rivers of France evolve..."
Why it Matters: The embedding model assigned a higher similarity score to the wrong paragraph because it explicitly contained the word "France" (matching the semantic concept of "country" in the query), despite the ground-truth fact existing in a neighboring paragraph. In a real-world RAG system, feeding this confidently incorrect context to an LLM will force a hallucination.

### Next Steps
If given more time, I would test the following specific architectural adjustments to mitigate semantic bleed:
a.Hybrid Search (Sparse + Dense): Pure dense retrieval often over-indexes on general semantic proximity. I would combine the FAISS dense embeddings with BM25 keyword scoring using Reciprocal Rank Fusion (RRF) to ensure exact entity matches are weighted properly.
b.Cross-Encoder Re-Ranking: I would implement a two-stage retrieval pipeline. First, use FAISS to fetch a wider net of candidates ($K=10$), then pass them through a cross-encoder (e.g., ms-marco-MiniLM-L-6-v2). Because cross-encoders perform joint self-attention across both the query and the chunk simultaneously, they are significantly more robust at distinguishing fine-grained relationships than isolated bi-encoder vectors.
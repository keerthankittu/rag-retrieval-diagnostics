import faiss
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

def run_rag_evaluation():
    print("1. Loading SQuAD v2 sample dataset...")
    # Load 100 items from SQuAD v2
    dataset = load_dataset("rajpurkar/squad_v2", split="validation[:100]")

    # Build unique document corpus
    documents = list(set([item["context"] for item in dataset]))

    print(f"Loaded {len(documents)} unique documents across 100 QA pairs.\n")

    # 2. Embed Documents
    print("2. Indexing documents in FAISS...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    doc_embeddings = model.encode(documents, show_progress_bar=False).astype('float32')

    dimension = doc_embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(doc_embeddings)

    # 3. Batch Evaluation over dataset questions
    hits = 0
    total = len(dataset)
    failures = []

    print("3. Running evaluation across dataset questions...\n")
    for idx, item in enumerate(dataset):
        query = item["question"]
        true_context = item["context"]
        
        # Embed query and search FAISS
        query_emb = model.encode([query]).astype('float32')
        distances, indices = index.search(query_emb, k=2)

        # Check if the correct context was retrieved in Top 2
        retrieved_contexts = [documents[i] for i in indices[0]]
        
        if true_context in retrieved_contexts:
            hits += 1
        else:
            # Save failure case for Part B analysis
            failures.append({
                "query": query,
                "true_context": true_context,
                "retrieved_context": retrieved_contexts[0],
                "is_unanswerable": len(item["answers"]["text"]) == 0
            })

    # Output Metric for Part A
    hit_rate = (hits / total) * 100
    print("=" * 40)
    print(f"PART A BASELINE METRIC:")
    print(f"Retrieval Hit Rate @ 2: {hit_rate:.2f}% ({hits}/{total})")
    print("=" * 40)

    # Part B Preview: Diagnostic of breaking cases
    print(f"\nPART B DISCOVERY: Found {len(failures)} retrieval failure cases.")
    if failures:
        print("\nExample Failure Case:")
        print(f"Query: {failures[0]['query']}")
        print(f"Is Question Unanswerable in Dataset?: {failures[0]['is_unanswerable']}")
        print(f"True Context Snippet: {failures[0]['true_context'][:120]}...")
        print(f"Incorrectly Retrieved Snippet: {failures[0]['retrieved_context'][:120]}...")

if __name__ == "__main__":
    run_rag_evaluation()
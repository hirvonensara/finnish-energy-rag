from typing import List, Dict
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import logging

# -----------------------------
# Logging setup
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# -----------------------------
# Settings
# -----------------------------
MODEL_NAME = "all-MiniLM-L6-v2"
CONFIDENCE_THRESHOLD = 0.25  # empirical

# -----------------------------
# Load FAISS index + chunks
# -----------------------------
def load_index() -> tuple[faiss.Index, List[Dict[str, object]]]:
    index = faiss.read_index("vectorstore/index.faiss")
    with open("vectorstore/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    logger.info(f"Loaded FAISS index with {index.ntotal} vectors")
    return index, chunks


# -----------------------------
# Retrieve chunks above threshold
# -----------------------------
def retrieve_chunks(query: str, k: int = 5) -> List[Dict[str, object]]:
    index, chunks = load_index()
    model = SentenceTransformer(MODEL_NAME)

    # Multi-query simple split (by '?')
    sub_queries = [q.strip() for q in query.split("?") if q.strip()]
    if not sub_queries:
        sub_queries = [query]

    all_hits = []

    for sub_q in sub_queries:
        logger.info(f"Processing sub-query: {sub_q}")
        vec = model.encode([sub_q])
        D, I = index.search(np.array(vec, dtype="float32"), k)

        for score, idx in zip(D[0], I[0]):
            if score >= CONFIDENCE_THRESHOLD:
                hit = {
                    "score": float(score),
                    "text": chunks[idx]["text"],
                    "source": chunks[idx]["source"],
                    "page": chunks[idx]["page"]
                }
                all_hits.append(hit)
                logger.info(f"Hit: {hit['source']} p{hit['page']} score={hit['score']:.3f}")

    # Deduplicate
    seen_texts = set()
    unique_hits = []
    for hit in all_hits:
        if hit["text"] not in seen_texts:
            unique_hits.append(hit)
            seen_texts.add(hit["text"])

    logger.info(f"Total unique hits returned: {len(unique_hits)}")
    # Sort by score descending
    return sorted(unique_hits, key=lambda x: x["score"], reverse=True)


# -----------------------------
# Quick test
# -----------------------------
if __name__ == "__main__":
    test_query = "What is Fingrid's role in the Finnish electricity system?"
    hits = retrieve_chunks(test_query, k=5)
    for i, hit in enumerate(hits[:3]):
        print(f"\n--- Hit {i+1} ---")
        print(f"Source: {hit['source']} | Page: {hit['page']} | Score: {hit['score']:.3f}")
        print(hit['text'][:300], "...")

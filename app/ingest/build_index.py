from typing import List, Dict
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from pdf_ingest import load_and_chunk_pdfs

MODEL_NAME: str = "all-MiniLM-L6-v2"


def build_index() -> None:
    chunks: List[Dict[str, object]] = load_and_chunk_pdfs("data/raw")

    model = SentenceTransformer(MODEL_NAME)
    texts: List[str] = [str(c["text"]) for c in chunks]

    embeddings: np.ndarray = model.encode(
        texts,
        show_progress_bar=True,
    )

    dim: int = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))

    faiss.write_index(index, "vectorstore/index.faiss")

    with open("vectorstore/chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    print(f"Indexed {len(chunks)} chunks")


if __name__ == "__main__":
    build_index()

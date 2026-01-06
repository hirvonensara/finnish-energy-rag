import pickle
from typing import List, Dict

# Load chunks from vectorstore
with open("vectorstore/chunks.pkl", "rb") as f:
    chunks: List[Dict[str, object]] = pickle.load(f)

print(f"Total saved chunks: {len(chunks)}\n")

# Inspect first 3 chunks
for i, c in enumerate(chunks[:3]):
    print(f"--- Chunk {i+1} ---")
    print(f"Source: {c['source']} | Page: {c['page']} | ID: {c['chunk_id']}")
    print(c['text'][:300], "...\n")  # first 300 characters

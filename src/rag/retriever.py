import numpy as np
from src.rag.vector_store import model

def retrieve(query, index, chunks, top_k=5):
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    scores, indices = index.search(
        np.array(query_embedding, dtype="float32"),
        top_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            results.append({
                "text": chunks[idx]["text"],
                "page": chunks[idx]["page"],
                "source": chunks[idx]["source"],
                "score": float(score)
            })

    return results

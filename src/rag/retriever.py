import numpy as np
from src.rag.vector_store import model

FINANCIAL_SYNONYMS = {
    "revenue": [
        "net sales",
        "total net sales",
        "sales",
        "consolidated statements of operations"
    ],
    "profit": [
        "net income",
        "earnings",
        "operating income"
    ],
    "expenses": [
        "operating expenses",
        "cost of sales",
        "research and development"
    ],
    "assets": [
        "total assets",
        "current assets",
        "property and equipment"
    ],
    "debt": [
        "total liabilities",
        "long term debt",
        "borrowings"
    ]
}


def expand_query(query):
    expanded_terms = [query]
    query_lower = query.lower()

    for keyword, synonyms in FINANCIAL_SYNONYMS.items():
        if keyword in query_lower:
            expanded_terms.extend(synonyms)

    return " ".join(expanded_terms)


def retrieve(query, index, chunks, top_k=5):
    query_embedding = model.encode(
        [expand_query(query)],
        convert_to_numpy=True,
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
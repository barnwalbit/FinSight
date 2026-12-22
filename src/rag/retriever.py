
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = None
document_matrix = None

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
    global vectorizer, document_matrix

    if vectorizer is None:
        texts = [chunk["text"] for chunk in chunks]

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=50000,
            sublinear_tf=True
        )

        document_matrix = vectorizer.fit_transform(texts)

    expanded_query = expand_query(query)

    query_vector = vectorizer.transform([expanded_query])

    scores = (
        document_matrix @ query_vector.T
    ).toarray().flatten()

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for idx in top_indices:
        if scores[idx] > 0:
            results.append({
                "text": chunks[idx]["text"],
                "page": chunks[idx]["page"],
                "source": chunks[idx]["source"],
                "score": float(scores[idx])
            })

    return results

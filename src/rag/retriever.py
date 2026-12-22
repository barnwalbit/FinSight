
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = None
document_matrix = None


def retrieve(query, index, chunks, top_k=5):
    global vectorizer, document_matrix

    if vectorizer is None:
        texts = [chunk["text"] for chunk in chunks]

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=50000
        )

        document_matrix = vectorizer.fit_transform(texts)

    query_embedding = vectorizer.transform([query])

    scores = (document_matrix @ query_embedding.T).toarray().flatten()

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

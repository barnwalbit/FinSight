import joblib
from pathlib import Path
from functools import lru_cache
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="FinSight API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_rag_data():
    from src.rag.vector_store import create_vector_store

    chunks = joblib.load(
        ROOT / "data" / "processed" / "financial_chunks.pkl"
    )

    return create_vector_store(chunks)


@app.get("/")
def home():
    return {"message": "FinSight API is running"}


class QueryRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_question(request: QueryRequest):
    from src.rag.retriever import retrieve
    from src.rag.llm import generate_answer

    index, chunks = load_rag_data()

    results = retrieve(request.question, index, chunks)

    if not results:
        return {
            "answer": "No relevant information was found in the uploaded documents.",
            "sources": []
        }

    context = "\n\n".join(
        f"Source: {r['source']}, Page: {r['page']}\n{r['text']}"
        for r in results
    )

    answer = generate_answer(request.question, context)

    sources = list({
        (r["source"], r["page"])
        for r in results
    })

    return {
        "answer": answer,
        "sources": [
            {"file": source, "page": page}
            for source, page in sources
        ]
    }


class SentimentRequest(BaseModel):
    text: str


@app.post("/sentiment")
def analyze_sentiment(request: SentimentRequest):
    from src.sentiment.predict import predict_sentiment

    return predict_sentiment(request.text)


class RiskRequest(BaseModel):
    features: dict[str, float]


@app.post("/risk")
def analyze_risk(request: RiskRequest):
    from src.prediction.risk import predict_risk

    return predict_risk(request.features)
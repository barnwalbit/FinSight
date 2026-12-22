import faiss
import joblib
from pathlib import Path
from fastapi import FastAPI

from pydantic import BaseModel
from src.rag.retriever import retrieve
from src.rag.llm import generate_answer
from src.prediction.risk import predict_risk
from src.sentiment.predict import predict_sentiment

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

index = faiss.read_index(
    str(ROOT / "data" / "processed" / "financial_docs.index")
)

chunks = joblib.load(
    ROOT / "data" / "processed" / "financial_chunks.pkl"
)


@app.get("/")
def home():
    return {"message": "FinSight API is running"}


class QueryRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_question(request: QueryRequest):
    results = retrieve(request.question, index, chunks)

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
    return predict_sentiment(request.text)

class RiskRequest(BaseModel):
    features: dict[str, float]


@app.post("/risk")
def analyze_risk(request: RiskRequest):
    return predict_risk(request.features)
# FinSight

**Ask questions about financial reports, gauge news sentiment, and flag potential financial distress, all in one app.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Open_FinSight-2563EB?style=for-the-badge&logo=streamlit&logoColor=white)](https://finsight-686.streamlit.app/)


## Features

| Module | What it does | Built with |
|:--|:--|:--|
| **Document Intelligence** | Answers questions about an indexed financial report, with source references | RAG, Sentence Transformers, FAISS, Groq API |
| **Sentiment Analysis** | Classifies a news headline as positive, negative or neutral | FinBERT, Hugging Face Transformers |
| **Financial Risk** | Predicts financial distress from a CSV of features `x1`–`x83`, with explanations | LightGBM, scikit-learn, SHAP |

## Architecture

```mermaid
flowchart LR
    U([User]) --> S[Streamlit UI]
    S --> A[FastAPI backend]
    A --> R[RAG: Sentence Transformers + FAISS]
    R --> G[Groq LLM]
    A --> F[FinBERT sentiment]
    A --> L[LightGBM + SHAP]
```

**Deployment:** Google Cloud Run and Streamlit Community Cloud.

## Getting Started

**Prerequisites:** Python 3.13 and a Groq API key.

```bash
git clone https://github.com/barnwalbit/FinSight.git
cd FinSight

python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt
pip install -r app/requirements.txt
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_api_key
```

Start the backend:

```bash
uvicorn src.api.main:app --reload
```

In a second terminal (with the virtual environment activated), start the frontend:

```bash
streamlit run app/streamlit.py
```

Then open <http://localhost:8501>.

## Project Structure

```text
FinSight/
├── app/                # Streamlit frontend
├── data/               # Raw data, processed data, documents
├── models/             # Trained models
├── notebooks/          # Experiments
├── reports/            # Evaluation reports
└── src/
    ├── api/            # FastAPI backend
    ├── prediction/     # Distress prediction
    ├── preprocessing/  # Data preparation
    ├── rag/            # Retrieval and answer generation
    └── sentiment/      # FinBERT inference
```

## Roadmap

- [ ] Better retrieval from financial tables
- [ ] Fine-tuned financial sentiment model
- [ ] Automated testing and CI/CD
- [ ] Authentication and persistent storage
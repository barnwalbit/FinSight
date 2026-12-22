# FinSight

FinSight is a financial analysis application that brings together document question answering, financial news sentiment analysis, and financial distress prediction.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Open_FinSight-2563EB?style=for-the-badge&logo=streamlit&logoColor=white)](https://finsight-686.streamlit.app/)

## The Platform

**1. Document Intelligence**

Upload a financial report in PDF format and ask questions about its contents. The system retrieves relevant passages using TF-IDF and uses the Groq API to generate answers grounded in the document, with source and page references.

**2. News Sentiment Analysis**

Uses FinBERT to classify financial news headlines as positive, negative, or neutral.

**3. Financial Distress Prediction**

Uses a trained LightGBM classifier to predict financial distress from structured financial features (`x1`–`x83`). SHAP is used to explain predictions and identify influential features.

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI, Python |
| Document retrieval | PDF extraction, text chunking, TF-IDF |
| LLM integration | Groq API |
| Sentiment analysis | FinBERT, Hugging Face Transformers |
| Risk prediction | LightGBM, scikit-learn |
| Explainability | SHAP |
| Deployment | Google Cloud Run, Streamlit Community Cloud |

## Deployment

FinSight uses a separate frontend and backend deployment:

- **Frontend:** Streamlit Community Cloud
- **Backend:** FastAPI deployed on Google Cloud Run

The Streamlit application communicates with the deployed FastAPI backend for document processing and model inference.

## Run Locally

### Prerequisites
- Python 3.13
- Groq API key

### Clone the repository

```bash
git clone https://github.com/barnwalbit/FinSight.git
cd FinSight
```

### Set up the environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
pip install -r app/requirements.txt
```

### Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_api_key
```

### Start the backend

```bash
uvicorn src.api.main:app --reload
```

### Start the frontend

Open another terminal, activate the virtual environment, and run:

```bash
streamlit run app/streamlit.py
```

Open <http://localhost:8501> to access the application.

## Project Structure

```text
FinSight/
├── app/                # Streamlit frontend
├── data/               # Datasets and financial documents
├── models/             # Trained models
├── notebooks/          # Experiments and analysis
├── reports/            # Evaluation reports
├── src/
│   ├── api/            # FastAPI backend
│   ├── prediction/     # Financial distress prediction
│   ├── preprocessing/  # Data preprocessing
│   ├── rag/            # Document retrieval and QA
│   └── sentiment/      # FinBERT inference
├── Dockerfile
└── requirements.txt
```

## Roadmap

- [ ] Improve retrieval from financial tables.
- [ ] Experiment with fine-tuning FinBERT.
- [ ] Improve financial distress prediction.
- [ ] Add automated testing and CI/CD.
- [ ] Add authentication and persistent storage.

# FinSight — AI-Powered Financial Intelligence Platform

FinSight is an AI-powered financial intelligence platform that combines financial document analysis, sentiment classification, and financial distress prediction in a single interface.

## Features

### 1. Financial Document Intelligence
- Retrieval-Augmented Generation (RAG) pipeline for financial PDF documents.
- Semantic search using Sentence Transformers.
- FAISS-based vector similarity search.
- Groq LLM integration for context-grounded answers.
- Source document and page references.

### 2. Financial News Sentiment Analysis
- Financial sentiment classification using FinBERT.
- Predicts positive, negative, or neutral sentiment.
- Returns prediction confidence.

### 3. Financial Distress Prediction
- LightGBM-based binary classification model.
- Handles class imbalance using `scale_pos_weight`.
- Uses a company-wise train-test split.
- SHAP-based feature importance analysis.
- Validation-based classification threshold.

## Tech Stack

- **Language:** Python
- **Machine Learning:** LightGBM, Scikit-learn, SHAP
- **NLP:** FinBERT, Transformers, Sentence Transformers
- **RAG:** FAISS, LangChain Text Splitters
- **LLM:** Groq API
- **Backend:** FastAPI
- **Frontend:** Streamlit
- **Data Processing:** Pandas, NumPy

## Project Structure

```text
FinSight/
├── app/
│   └── streamlit.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── documents/
├── models/
├── notebooks/
├── reports/
├── src/
│   ├── api/
│   ├── prediction/
│   ├── preprocessing/
│   ├── rag/
│   └── sentiment/
├── .env.example
├── .gitignore
├── README.md
├── render.yaml
└── requirements.txt
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/barnwalbit/FinSight.git
cd FinSight
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and add your Groq API key:

```env
GROQ_API_KEY=yourAPIkey
```

### 5. Start the FastAPI backend

```bash
uvicorn src.api.main:app --reload
```

### 6. Start the Streamlit frontend

Open a separate terminal and run:

```bash
streamlit run app/streamlit.py
```

## Model Evaluation and Limitations

- The FinBERT model was evaluated on a held-out financial news dataset. Its baseline performance indicates scope for further fine-tuning.
- The financial distress dataset is highly imbalanced, and the held-out test set contains relatively few distressed observations.
- The distress classification threshold was selected using validation data.
- The current risk model is an experimental prototype, not a production-grade financial decision system.

## Future Improvements

- Fine-tune FinBERT on the financial news dataset.
- Improve financial distress detection and recall.
- Add more financial documents and document formats.
- Improve source attribution in RAG responses.
- Deploy the frontend and backend.

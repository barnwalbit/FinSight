FROM python:3.11-slim
WORKDIR /app
ENV HF_HOME=/app/hf_cache
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8080}
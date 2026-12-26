FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

# Build the index on first start if it does not exist yet, then launch the UI.
CMD ["sh", "-c", "[ -f vectorstore/chroma/manifest.json ] || python ingest.py; streamlit run app.py --server.headless=true --server.port=8501 --server.address=0.0.0.0"]

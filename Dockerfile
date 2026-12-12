# Build: docker compose --profile app build

FROM python:3.14-slim AS base

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

RUN useradd --create-home --uid 10001 app \
    && mkdir -p reports/charts logs \
    && chown -R app:app reports logs


FROM base AS backend

COPY requirements.txt constraints.txt ./

# The CPU build of PyTorch avoids several gigabytes of GPU files.
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt -c constraints.txt

# Include the embedding model so that startup needs no download.
ENV HF_HOME=/opt/huggingface
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1

COPY config config
COPY agents agents
COPY database database
COPY memory memory
COPY mcp_server mcp_server
COPY ml ml
COPY rag rag
COPY tools tools
COPY workflows workflows
COPY backend backend

USER app

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s CMD \
    ["python", "-c", "import urllib.request; \
urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]


FROM base AS frontend

COPY requirements-frontend.txt constraints.txt ./

RUN pip install --no-cache-dir \
        -r requirements-frontend.txt -c constraints.txt

COPY config config
COPY frontend frontend

ENV PYTHONPATH=/app

USER app

EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s CMD \
    ["python", "-c", "import urllib.request; \
urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]

CMD ["streamlit", "run", "frontend/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]

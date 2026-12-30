FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    PORT=8501

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding model in, so the first visitor doesn't wait for a download.
COPY src/__init__.py src/__init__.py
COPY src/library src/library
RUN python -c "from src.library.embedder import embed_queries; embed_queries(['ready'])"  \
    && chmod -R a+rX "$FASTEMBED_CACHE_PATH"

COPY .streamlit/config.toml .streamlit/config.toml
COPY src src
COPY data/sources.json data/sources.json
COPY index index
COPY app.py .

RUN useradd --create-home --uid 10001 app
USER app
ENV HF_HUB_OFFLINE=1

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import os, urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/_stcore/health', timeout=4)"

CMD ["sh", "-c", "exec streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0"]

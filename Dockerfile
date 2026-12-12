FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    MODEL_DIR=/models/mmbert-mt-v15 \
    CACHE_DB=/data/decisions.db

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd -r -u 1000 appuser && mkdir -p /data && chown appuser:appuser /data

COPY --chown=appuser:appuser src/parse.py src/classifier.py src/cache.py src/arr_lookup.py src/app.py ./
COPY --chown=appuser:appuser models/mmbert-mt-v15/ /models/mmbert-mt-v15/
RUN ln -s /models/mmbert-mt-v15 /models/mmbert-ft-v6 \
 && ln -s /models/mmbert-mt-v15 /models/mmbert-ft-v8 \
 && ln -s /models/mmbert-mt-v15 /models/mmbert-ft-v12
USER appuser

EXPOSE 8945

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8945/health', timeout=3)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8945", "--workers", "1"]

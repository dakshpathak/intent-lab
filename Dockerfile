# Serves the TF-IDF backend by default: small image, sub-millisecond predictions.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 INTENT_BACKEND=tfidf
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY intentlab ./intentlab
COPY data ./data
COPY models/tfidf_logreg.pkl ./models/tfidf_logreg.pkl
RUN useradd --uid 10001 --no-create-home app
USER 10001
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/health')"
CMD ["uvicorn", "intentlab.api:app", "--host", "0.0.0.0", "--port", "8080"]

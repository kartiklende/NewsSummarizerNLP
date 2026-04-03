FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV NLTK_DATA=/app/nltk_data

COPY requirements.txt .
RUN mkdir -p /app/nltk_data \
    && pip install --no-cache-dir -r requirements.txt \
    && python -c "import nltk; d='/app/nltk_data'; nltk.download('punkt', download_dir=d); nltk.download('punkt_tab', download_dir=d); nltk.download('stopwords', download_dir=d)"

COPY main.py summarizer.py ./
COPY sources ./sources
COPY static ./static

RUN useradd --create-home --shell /bin/bash --uid 1000 appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD sh -c "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"

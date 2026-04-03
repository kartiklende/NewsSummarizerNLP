# AGENTS.md

## Architecture Overview
NewsLens is a FastAPI web app for extractive NLP news summarization. Core components:
- `main.py`: FastAPI routes, CORS, static file serving. Global headline cache in `_headline_cache`.
- `summarizer.py`: `ExtractiveSummarizer` class using sumy library. Converts `compression_pct` to sentence count. Computes custom metrics (ROUGE, Flesch, cohesion).
- `sources/`: Modular input handlers — `newsapi_source.py` (NewsAPI fetch), `url_source.py` (newspaper3k scrape), `file_source.py` (txt/pdf extraction).
- `static/index.html`: Single-page web UI with tabs for live headlines, URL, text, file inputs. Global compression slider.

Data flows: Input sources → text extraction → summarization with metrics → JSON response + UI rendering.

## Key Workflows
- **Setup**: `pip install -r requirements.txt`; `python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"`. Set `NEWSAPI_KEY` env var or pass via `x-newsapi-key` header.
- **Run**: `python main.py` or `uvicorn main:app --reload --host 0.0.0.0 --port 8000`. UI at `/`, API docs at `/docs`.
- **Debug**: Headlines cached in global list; summarize by index. Minimum text 80 chars. Errors via HTTPException with detail strings.

## Conventions & Patterns
- **Summarization**: Use `compression_pct` (10-60%) instead of fixed sentence count. Methods: `"lsa"` (default, general), `"lexrank"` (long articles), `"luhn"` (fast, frequency-based).
- **API Keys**: NewsAPI key required for headlines; fallback to env var if not in header.
- **File Handling**: Supports `.txt` (UTF-8/latin-1) and `.pdf` (via pdfplumber). Extract text before summarizing.
- **Metrics**: Always include in responses — compression %, ROUGE precision, Flesch ease, cohesion score. Use `summarize_with_metrics()` for full output.
- **UI Integration**: Static HTML served at `/static/index.html`. Client-side JS handles API calls, rendering cards/metrics. Global compression affects all tabs.
- **Error Handling**: Raise `HTTPException` with status/detail. Check text length, API responses. Scrape fallbacks for headlines (content + description).

## Integration Points
- **NewsAPI**: Fetch top headlines via `fetch_newsapi_headlines()`. Params: category, country, top_n (1-50), query. Returns list of dicts with title, description, url, etc.
- **URL Scraping**: `scrape_url()` with newspaper3k. Returns dict with title, text, authors, etc. Handles extraction failures.
- **File Upload**: Async endpoint with `UploadFile`. Extract via `extract_text_from_file()` — supports txt/pdf.
- **Summarization**: Instantiate `ExtractiveSummarizer()` once. Call `summarize_with_metrics(text, compression_pct, method)` for summary + metrics dict.

## Examples
- Summarize text: `POST /summarize/text` with `{"text": "...", "compression_pct": 40, "method": "lsa"}` → returns `{"summary": "...", "method": "lsa", "compression_pct": 40, "metrics": {...}}`
- Fetch headlines: `GET /news/headlines?category=technology&country=us&top_n=10` (with `x-newsapi-key` header) → `{"total": 10, "articles": [{"index": 0, "title": "...", ...}]}`
- Summarize headline: `POST /news/summarize/0` with `{"compression_pct": 40, "method": "lsa"}` (scrapes URL if needed, uses cache content as fallback)</content>
<parameter name="filePath">C:\Users\lende\PycharmProjects\NewsSummary\AGENTS.md

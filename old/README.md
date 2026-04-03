# NewsLens — NLP News Summarization System

Extractive summarization via FastAPI. Supports live headlines (NewsAPI), URL scraping, raw text, and file upload.

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download NLTK data (run once)
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

### 3. Set your NewsAPI key
Get a free key from https://newsapi.org

```bash
# Linux / macOS
export NEWSAPI_KEY=your_key_here

# Windows
set NEWSAPI_KEY=your_key_here
```

### 4. Run the server
```bash
python main.py
# or
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** for the UI, or **http://localhost:8000/docs** for the Swagger API explorer.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/news/headlines` | Fetch live top-N headlines |
| `POST` | `/news/summarize/{index}` | Summarize headline by index |
| `POST` | `/summarize/url` | Scrape + summarize a URL |
| `POST` | `/summarize/text` | Summarize raw text |
| `POST` | `/summarize/file` | Upload .txt/.pdf and summarize |
| `GET`  | `/health` | Health check |

### Query params for `/news/headlines`
| Param | Default | Options |
|-------|---------|---------|
| `category` | `general` | general, technology, business, science, health, sports, entertainment |
| `country` | `us` | us, gb, in, au, ca, … |
| `top_n` | `10` | 1–50 |
| `query` | *(none)* | keyword filter |

### Summarization methods
| Method | Description |
|--------|-------------|
| `lsa` | Latent Semantic Analysis — best general-purpose |
| `lexrank` | Graph-based, good for long articles |
| `luhn` | Frequency-based, fast |

---

## Project Structure

```
news_summarizer/
├── main.py                  # FastAPI app + all routes
├── summarizer.py            # ExtractiveSummarizer (sumy wrapper)
├── requirements.txt
├── sources/
│   ├── url_source.py        # newspaper3k scraper
│   ├── newsapi_source.py    # NewsAPI.org client
│   └── file_source.py       # TXT/PDF text extractor
└── static/
    └── index.html           # Web UI (served at /)
```

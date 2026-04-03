"""
News Summarization API v5
- compression: low/medium/high
- NewsAPI key from env only
- Country removed from headlines endpoint
- /news/article/{index} returns full scraped text for spotlight view
"""

import os
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

from summarizer import ExtractiveSummarizer
from sources.url_source import scrape_url
from sources.newsapi_source import fetch_newsapi_headlines
from sources.file_source import extract_text_from_file
from dotenv import load_dotenv
load_dotenv()


def _ensure_nltk_data() -> None:
    """NLTK 3.9+ expects punkt_tab; sumy uses the English sentence tokenizer."""
    import nltk

    root = os.getenv("NLTK_DATA", "").strip()
    kwargs: Dict[str, Any] = {"quiet": True}
    if root:
        kwargs["download_dir"] = root
    for pkg in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(pkg, **kwargs)


_ensure_nltk_data()

app = FastAPI(title="NewsLens API", version="5.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory="static"), name="static")

summarizer = ExtractiveSummarizer()
_headline_cache: List[dict] = []


# ── Schemas ───────────────────────────────────────────────────────────────────

class TextRequest(BaseModel):
    text: str
    compression: str = "medium"
    method: str = "lsa"

class UrlRequest(BaseModel):
    url: str
    compression: str = "medium"
    method: str = "lsa"

class HeadlineSummarizeRequest(BaseModel):
    compression: str = "medium"
    method: str = "lsa"

class SummaryResponse(BaseModel):
    title: Optional[str] = None
    summary: str
    method: str
    compression: str
    source_url: Optional[str] = None
    metrics: Dict[str, Any] = {}

class HeadlineItem(BaseModel):
    index: int
    title: str
    description: str
    url: str
    image: str
    source: str
    published_at: str

class HeadlinesResponse(BaseModel):
    total: int
    category: str
    articles: List[HeadlineItem]

class ArticleDetail(BaseModel):
    index: int
    title: str
    url: str
    image: str
    source: str
    published_at: str
    description: str
    full_text: str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    with open(os.path.join(os.path.dirname(__file__), "static", "index.html"), encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.get("/health")
def health():
    return {"status": "ok", "version": "5.0.0"}

@app.post("/summarize/text", response_model=SummaryResponse)
def summarize_text(req: TextRequest):
    if len(req.text.strip()) < 80:
        raise HTTPException(400, "Text too short.")
    result = summarizer.summarize_with_metrics(req.text, req.compression, req.method)
    return SummaryResponse(summary=result["summary"], method=req.method,
                           compression=req.compression, metrics=result["metrics"])

@app.post("/summarize/url", response_model=SummaryResponse)
def summarize_url(req: UrlRequest):
    article = scrape_url(req.url)
    result = summarizer.summarize_with_metrics(article["text"], req.compression, req.method)
    return SummaryResponse(title=article.get("title"), summary=result["summary"],
                           method=req.method, compression=req.compression,
                           source_url=req.url, metrics=result["metrics"])

@app.post("/summarize/file", response_model=SummaryResponse)
async def summarize_file(
    file: UploadFile = File(...),
    compression: str = Query("medium"),
    method: str = Query("lsa"),
):
    content = await file.read()
    text = extract_text_from_file(file.filename, content)
    if len(text.strip()) < 80:
        raise HTTPException(400, "File content too short.")
    result = summarizer.summarize_with_metrics(text, compression, method)
    return SummaryResponse(title=file.filename, summary=result["summary"],
                           method=method, compression=compression, metrics=result["metrics"])

@app.get("/news/headlines", response_model=HeadlinesResponse)
def get_headlines(
    category: str = Query("general"),
    top_n: int = Query(10, ge=1, le=50),
    query: Optional[str] = Query(None),
):
    global _headline_cache
    articles = fetch_newsapi_headlines(category=category, page_size=top_n, query=query)
    _headline_cache = articles
    return HeadlinesResponse(
        total=len(articles), category=category,
        articles=[HeadlineItem(index=i, **{k: v for k, v in art.items() if k != "content"})
                  for i, art in enumerate(articles)],
    )

@app.get("/news/article/{index}", response_model=ArticleDetail)
def get_article_detail(index: int):
    """Fetch and return full article text for spotlight view."""
    if not _headline_cache:
        raise HTTPException(400, "No headlines loaded.")
    if index < 0 or index >= len(_headline_cache):
        raise HTTPException(404, "Index out of range.")
    art = _headline_cache[index]
    full_text = ""
    try:
        scraped = scrape_url(art["url"])
        full_text = scraped["text"]
    except Exception:
        full_text = " ".join(filter(None, [art.get("content",""), art.get("description","")]))
    return ArticleDetail(
        index=index,
        title=art["title"],
        url=art["url"],
        image=art["image"],
        source=art["source"],
        published_at=art["published_at"],
        description=art["description"],
        full_text=full_text,
    )

@app.post("/news/summarize/{index}", response_model=SummaryResponse)
def summarize_headline(index: int, req: HeadlineSummarizeRequest):
    if not _headline_cache:
        raise HTTPException(400, "No headlines loaded.")
    if index < 0 or index >= len(_headline_cache):
        raise HTTPException(404, "Index out of range.")
    art = _headline_cache[index]
    try:
        scraped = scrape_url(art["url"])
        text = scraped["text"]
    except Exception:
        text = " ".join(filter(None, [art.get("content",""), art.get("description","")]))
    if len(text.strip()) < 80:
        raise HTTPException(422, "Not enough content to summarize.")
    result = summarizer.summarize_with_metrics(text, req.compression, req.method)
    return SummaryResponse(title=art["title"], summary=result["summary"],
                           method=req.method, compression=req.compression,
                           source_url=art["url"], metrics=result["metrics"])

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    reload = os.getenv("ENV", "").lower() != "production"
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=reload)
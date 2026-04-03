"""
News Summarization API v4
- compression_pct replaces num_sentences
- newsapi_key accepted via header or env fallback
"""

import os
from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

from summarizer import ExtractiveSummarizer
from sources.url_source import scrape_url
from sources.newsapi_source import fetch_newsapi_headlines
from sources.file_source import extract_text_from_file

app = FastAPI(
    title="NewsLens Summarization API",
    description="Extractive NLP summarization with quality metrics.",
    version="4.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory="static"), name="static")

summarizer = ExtractiveSummarizer()
_headline_cache: List[dict] = []


# ── Schemas ──────────────────────────────────────────────────────────────────

class TextRequest(BaseModel):
    text: str
    compression_pct: int = 40
    method: str = "lsa"

class UrlRequest(BaseModel):
    url: str
    compression_pct: int = 40
    method: str = "lsa"

class HeadlineSummarizeRequest(BaseModel):
    compression_pct: int = 40
    method: str = "lsa"

class SummaryResponse(BaseModel):
    title: Optional[str] = None
    summary: str
    method: str
    compression_pct: int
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
    country: str
    articles: List[HeadlineItem]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_api_key(x_newsapi_key: Optional[str]) -> str:
    """Use header key if provided, else fall back to env var."""
    return (x_newsapi_key or "").strip() or os.getenv("NEWSAPI_KEY", "")


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    with open(os.path.join(os.path.dirname(__file__), "static", "index.html"), encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "version": "4.0.0"}

@app.post("/summarize/text", response_model=SummaryResponse, tags=["Summarize"])
def summarize_text(req: TextRequest):
    if len(req.text.strip()) < 80:
        raise HTTPException(400, "Text too short (minimum ~80 characters).")
    result = summarizer.summarize_with_metrics(req.text, req.compression_pct, req.method)
    return SummaryResponse(summary=result["summary"], method=req.method,
                           compression_pct=req.compression_pct, metrics=result["metrics"])

@app.post("/summarize/url", response_model=SummaryResponse, tags=["Summarize"])
def summarize_url(req: UrlRequest):
    article = scrape_url(req.url)
    result = summarizer.summarize_with_metrics(article["text"], req.compression_pct, req.method)
    return SummaryResponse(title=article.get("title"), summary=result["summary"],
                           method=req.method, compression_pct=req.compression_pct,
                           source_url=req.url, metrics=result["metrics"])

@app.post("/summarize/file", response_model=SummaryResponse, tags=["Summarize"])
async def summarize_file(
    file: UploadFile = File(...),
    compression_pct: int = Query(40, ge=10, le=60),
    method: str = Query("lsa"),
):
    content = await file.read()
    text = extract_text_from_file(file.filename, content)
    if len(text.strip()) < 80:
        raise HTTPException(400, "File content too short to summarize.")
    result = summarizer.summarize_with_metrics(text, compression_pct, method)
    return SummaryResponse(title=file.filename, summary=result["summary"],
                           method=method, compression_pct=compression_pct,
                           metrics=result["metrics"])

@app.get("/news/headlines", response_model=HeadlinesResponse, tags=["Live News"])
def get_headlines(
    category: str = Query("general"),
    country: str = Query("us"),
    top_n: int = Query(10, ge=1, le=50),
    query: Optional[str] = Query(None),
    x_newsapi_key: Optional[str] = Header(None),
):
    global _headline_cache
    api_key = _get_api_key(x_newsapi_key)
    articles = fetch_newsapi_headlines(
        api_key=api_key, category=category,
        country=country, page_size=top_n, query=query,
    )
    _headline_cache = articles
    return HeadlinesResponse(
        total=len(articles), category=category, country=country,
        articles=[HeadlineItem(index=i, **{k: v for k, v in art.items() if k != "content"})
                  for i, art in enumerate(articles)],
    )

@app.post("/news/summarize/{index}", response_model=SummaryResponse, tags=["Live News"])
def summarize_headline(index: int, req: HeadlineSummarizeRequest):
    if not _headline_cache:
        raise HTTPException(400, "No headlines loaded. Call GET /news/headlines first.")
    if index < 0 or index >= len(_headline_cache):
        raise HTTPException(404, f"Index {index} out of range.")
    art = _headline_cache[index]
    try:
        scraped = scrape_url(art["url"])
        text = scraped["text"]
    except Exception:
        text = " ".join(filter(None, [art.get("content",""), art.get("description","")]))
    if len(text.strip()) < 80:
        raise HTTPException(422, "Not enough content to summarize.")
    result = summarizer.summarize_with_metrics(text, req.compression_pct, req.method)
    return SummaryResponse(title=art["title"], summary=result["summary"],
                           method=req.method, compression_pct=req.compression_pct,
                           source_url=art["url"], metrics=result["metrics"])

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
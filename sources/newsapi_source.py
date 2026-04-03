"""
Fetch top headlines from NewsAPI.org.
API key read from NEWSAPI_KEY env var.
Country param removed — defaults to US (most reliable with free tier).
"""

import os
import requests
from fastapi import HTTPException

NEWSAPI_BASE = "https://newsapi.org/v2/top-headlines"


def fetch_newsapi_headlines(
    category: str = "general",
    page_size: int = 10,
    query: str = None,
) -> list[dict]:
    api_key = os.getenv("NEWSAPI_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=500, detail="NEWSAPI_KEY environment variable is not set.")

    params = {
        "apiKey": api_key,
        "pageSize": min(page_size, 100),
        "country": "us",   # free tier works reliably only with us
    }
    if category and category != "all":
        params["category"] = category
    if query:
        params["q"] = query

    try:
        resp = requests.get(NEWSAPI_BASE, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"NewsAPI request failed: {e}")

    if data.get("status") != "ok":
        raise HTTPException(status_code=502, detail=data.get("message", "NewsAPI error"))

    articles = []
    for art in data.get("articles", []):
        articles.append({
            "title":        art.get("title") or "Untitled",
            "description":  art.get("description") or "",
            "url":          art.get("url") or "",
            "image":        art.get("urlToImage") or "",
            "source":       art.get("source", {}).get("name") or "",
            "published_at": art.get("publishedAt") or "",
            "content":      art.get("content") or art.get("description") or "",
        })
    return articles
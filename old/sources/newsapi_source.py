"""
Fetch top headlines from NewsAPI.org.
API key is passed in explicitly (from env var or user-supplied).
"""

import requests
from fastapi import HTTPException

NEWSAPI_BASE = "https://newsapi.org/v2/top-headlines"


def fetch_newsapi_headlines(
    api_key: str,
    category: str = "general",
    country: str = "us",
    page_size: int = 10,
    query: str = None,
) -> list[dict]:
    if not api_key or not api_key.strip():
        raise HTTPException(
            status_code=400,
            detail="NO_API_KEY"
        )

    params = {
        "apiKey": api_key.strip(),
        "pageSize": min(page_size, 100),
        "country": country,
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
            "title": art.get("title") or "Untitled",
            "description": art.get("description") or "",
            "url": art.get("url") or "",
            "image": art.get("urlToImage") or "",
            "source": art.get("source", {}).get("name") or "",
            "published_at": art.get("publishedAt") or "",
            "content": art.get("content") or art.get("description") or "",
        })
    return articles
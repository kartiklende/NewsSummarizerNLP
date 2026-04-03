"""
Scrape a news article from a URL using newspaper3k.
"""

from newspaper import Article
from fastapi import HTTPException


def scrape_url(url: str) -> dict:
    try:
        article = Article(url)
        article.download()
        article.parse()
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to scrape URL: {e}")

    text = article.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="No text content found at the given URL.")

    return {
        "title": article.title or "Untitled",
        "text": text,
        "authors": article.authors,
        "publish_date": str(article.publish_date) if article.publish_date else None,
        "top_image": article.top_image,
        "url": url,
    }
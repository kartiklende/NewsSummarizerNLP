"""
Extract plain text from uploaded files.
Supported: .txt, .pdf
"""

import io
from fastapi import HTTPException


def extract_text_from_file(filename: str, content: bytes) -> str:
    ext = filename.rsplit(".", 1)[-1].lower()

    if ext == "txt":
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return content.decode("latin-1")

    elif ext == "pdf":
        try:
            import pdfplumber
        except ImportError:
            raise HTTPException(500, "pdfplumber is not installed. Run: pip install pdfplumber")
        try:
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
            text = "\n".join(pages).strip()
        except Exception as e:
            raise HTTPException(422, f"Failed to read PDF: {e}")
        if not text:
            raise HTTPException(422, "No extractable text found in PDF.")
        return text

    else:
        raise HTTPException(415, f"Unsupported file type '.{ext}'. Supported: .txt, .pdf")
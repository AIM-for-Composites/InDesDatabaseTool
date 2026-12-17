"""
downloader.py
Downloads PDFs for relevant papers.
Pre-filters before downloading to avoid junk files.
Saves to ./downloads/ (relative path — portable across machines).
"""
import re
import time
from urllib.parse import urlparse

import requests
from pathlib import Path
from typing import List, Dict, Optional

# Relative path — works on any machine regardless of OS
DOWNLOAD_DIR = Path(__file__).parent / "downloads"
DOWNLOAD_DIR.mkdir(exist_ok=True)

MIN_PDF_BYTES = 50_000     # 50 KB  — smaller = probably not a real paper
MAX_PDF_BYTES = 30_000_000 # 30 MB  — larger = probably a book or dataset dump
RATE_LIMIT    = 1.5        # seconds between downloads (politeness)

SKIP_WORDS = {
    "syllabus", "form", "forms", "template", "brochure", "newsletter",
    "manual", "handbook", "slides", "presentation", "poster",
}


def looks_like_pdf(data: bytes) -> bool:
    """True if the bytes start with the PDF signature (allowing a short preamble)."""
    return b"%PDF-" in data[:1024]


def is_likely_paper_pdf(url: str) -> bool:
    """
    Pre-filter: check URL structure before downloading.
    Avoids fetching lab manuals, admin forms, slide decks.
    """
    url_lower = url.lower()

    # Must end in .pdf or contain /pdf/ in path
    if not (".pdf" in url_lower or "/pdf/" in url_lower):
        return False

    # Skip obvious non-papers. Match whole words in the URL path only:
    # plain substrings like "form" also hit "deformation", "performance",
    # "formulation" and "thermoforming", and "application" hits
    # "applications-of-composites", which threw away relevant papers.
    path_words = set(re.split(r"[^a-z0-9]+", urlparse(url_lower).path))
    if path_words & SKIP_WORDS:
        return False

    # Bonus: URL contains year (e.g. /2023/, /2024/) — good sign
    return True


def download_pdf(paper: Dict) -> Optional[str]:
    """
    Download a paper's PDF. Returns local file path string, or None on failure.
    Pre-checks URL structure, file size, and content-type.
    """
    pdf_url = paper.get("pdf_url", "")
    if not pdf_url:
        return None

    if not is_likely_paper_pdf(pdf_url):
        print(f"  [Download] Skipped (URL filter): {pdf_url[:60]}")
        return None

    # Build a clean filename from paper ID
    safe_id = re.sub(r"[^\w\-]", "_", paper["id"])
    filepath = DOWNLOAD_DIR / f"{safe_id}.pdf"

    # Skip if already downloaded
    if filepath.exists():
        return str(filepath)

    try:
        # HEAD request first — check size and content-type without downloading
        head = requests.head(pdf_url, timeout=10, allow_redirects=True)
        content_type = head.headers.get("Content-Type", "")
        content_length = int(head.headers.get("Content-Length", 0))

        # Some servers reject HEAD or omit the type; only trust a clear "not PDF".
        if head.ok and content_type and "pdf" not in content_type.lower() \
                and "octet-stream" not in content_type.lower():
            print(f"  [Download] Skipped (not PDF content-type): {pdf_url[:60]}")
            return None

        if content_length > MAX_PDF_BYTES:
            print(f"  [Download] Skipped (too large {content_length//1e6:.1f}MB): {pdf_url[:60]}")
            return None

        # Now actually download
        resp = requests.get(pdf_url, timeout=60, stream=True)
        resp.raise_for_status()

        buf = bytearray()  # appending to bytes was quadratic for large files
        for chunk in resp.iter_content(chunk_size=65536):
            buf.extend(chunk)
            if len(buf) > MAX_PDF_BYTES:
                print(f"  [Download] Aborted (exceeded size limit): {pdf_url[:60]}")
                return None
        data = bytes(buf)

        if not looks_like_pdf(data):
            # Paywalls and login pages often come back as HTML with a .pdf URL.
            print(f"  [Download] Skipped (not a PDF file): {pdf_url[:60]}")
            return None

        if len(data) < MIN_PDF_BYTES:
            print(f"  [Download] Skipped (too small {len(data)} bytes): {pdf_url[:60]}")
            return None

        filepath.write_bytes(data)
        print(f"  [Download] Saved: {filepath.name} ({len(data)//1024} KB)")
        time.sleep(RATE_LIMIT)
        return str(filepath)

    except requests.RequestException as e:
        print(f"  [Download] Failed: {e}")
        return None


def download_batch(papers: List[Dict]) -> List[Dict]:
    """
    Download PDFs for a list of papers. Updates pdf_path on each.
    
    Note: All input papers should already be marked as relevant.
    Papers that fail to download are still returned (without pdf_path).
    """
    downloaded = 0
    failed = 0
    
    for paper in papers:
        path = download_pdf(paper)
        if path:
            paper["pdf_path"] = path
            downloaded += 1
        else:
            failed += 1

    print(f"  [Download] {downloaded}/{len(papers)} PDFs saved | {failed} failed to download")
    return papers
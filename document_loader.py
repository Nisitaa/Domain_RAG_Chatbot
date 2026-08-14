"""
document_loader.py
-------------------
Handles reading uploaded PDF files and extracting text along with
metadata (source file name + page number) needed later for citing
answers back to the user.
"""

from dataclasses import dataclass
from typing import List, BinaryIO
from pypdf import PdfReader


@dataclass
class PageRecord:
    """A single page of extracted text plus its metadata."""
    text: str
    source: str   # original file name
    page: int     # 1-indexed page number


def load_pdf(file_obj: BinaryIO, file_name: str) -> List[PageRecord]:
    """
    Read a single PDF (file-like object, e.g. from Streamlit's uploader
    or a plain open('rb') handle) and return one PageRecord per
    non-empty page.
    """
    records: List[PageRecord] = []

    try:
        reader = PdfReader(file_obj)
    except Exception as exc:
        raise ValueError(f"Could not read '{file_name}': {exc}")

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            # Skip pages pypdf can't parse instead of crashing the whole run
            text = ""

        text = text.strip()
        if not text:
            # Skip empty / image-only pages safely.
            # (OCR could be plugged in here as an optional extension.)
            continue

        records.append(PageRecord(text=text, source=file_name, page=page_number))

    return records


def load_pdfs(files: List[tuple]) -> List[PageRecord]:
    """
    Load multiple PDFs.

    `files` is a list of (file_obj, file_name) tuples so this works both
    with Streamlit UploadedFile objects and plain local files.
    """
    all_records: List[PageRecord] = []
    for file_obj, file_name in files:
        all_records.extend(load_pdf(file_obj, file_name))
    return all_records

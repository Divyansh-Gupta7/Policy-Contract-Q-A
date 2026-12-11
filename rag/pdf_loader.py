"""Step 1: validate an uploaded PDF and extract text page by page with PyMuPDF."""
import pymupdf  # PyMuPDF (older code calls it "fitz")

from rag.config import MAX_FILE_MB, MAX_PAGES


class PDFError(ValueError):
    """Raised for any problem with the uploaded file. The UI shows the message."""


def validate_pdf_bytes(data: bytes) -> None:
    """Cheap checks BEFORE parsing: not empty, not too big, real PDF signature."""
    if not data:
        raise PDFError("The file is empty.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise PDFError(f"File is larger than {MAX_FILE_MB} MB.")
    # Every real PDF starts with the bytes %PDF. A renamed .exe or .docx will not.
    if not data[:1024].lstrip().startswith(b"%PDF"):
        raise PDFError("This is not a valid PDF file.")


def extract_pages(data: bytes) -> list[dict]:
    """Return [{"page": 1, "text": "..."}, ...] for pages that contain text.

    The PDF is opened from memory (stream=), so uploads are never written to disk.
    Page numbers are 1-based so they match what a human sees in a PDF viewer.
    """
    validate_pdf_bytes(data)
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupted file
        raise PDFError(f"Could not open PDF: {exc}") from exc

    with doc:
        if doc.needs_pass:
            raise PDFError("The PDF is password-protected.")
        if doc.page_count == 0:
            raise PDFError("The PDF has no pages.")
        if doc.page_count > MAX_PAGES:
            raise PDFError(f"The PDF has more than {MAX_PAGES} pages.")

        pages = []
        for i, page in enumerate(doc):
            text = page.get_text("text")
            text = " ".join(text.split())  # collapse newlines / repeated spaces
            if text:
                pages.append({"page": i + 1, "text": text})

    if not pages:
        raise PDFError("No extractable text found. It may be a scanned (image-only) PDF.")
    return pages

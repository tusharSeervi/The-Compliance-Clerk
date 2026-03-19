import os


def extract_text(pdf_path: str, max_pages: int = None) -> str:
    """
    Extract text from a PDF safely.

    - Skips empty pages
    - Handles corrupted PDFs
    - Supports optional page limit (performance optimization)
    """

    # ✅ Validate input
    if not pdf_path or not isinstance(pdf_path, str):
        raise ValueError("Valid PDF path is required.")

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if not pdf_path.lower().endswith(".pdf"):
        raise ValueError("File must be a PDF.")

    if os.path.getsize(pdf_path) == 0:
        return ""

    # ✅ Import inside to avoid unnecessary dependency errors
    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError("pdfplumber is not installed.") from exc

    collected_pages = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages = pdf.pages

            # ✅ Optional performance optimization
            if max_pages:
                pages = pages[:max_pages]

            for page in pages:
                try:
                    page_text = page.extract_text() or ""
                    page_text = page_text.strip()

                    if page_text:
                        collected_pages.append(page_text)

                except Exception:
                    # ✅ Skip problematic pages instead of crashing
                    continue

    except Exception as exc:
        raise RuntimeError(f"Failed to read PDF: {pdf_path}") from exc

    return "\n\n".join(collected_pages).strip()
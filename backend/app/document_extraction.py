"""Bounded PDF/DOCX text extraction with explicit OCR and corruption warnings."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
import zipfile

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader


MAX_PDF_PAGES = 100
MAX_EXTRACTED_CHARACTERS = 250_000
MAX_DOCX_UNCOMPRESSED_BYTES = 25 * 1024 * 1024
MAX_DOCX_ARCHIVE_ENTRIES = 2_000

# PDF line wrapping commonly inserts a discretionary hyphen. Remove it only
# when the continuation is a known word ending; otherwise preserve both words
# with a space so compounds such as "machine-learning" remain searchable.
_WORD_ENDINGS = {
    "able", "ably", "al", "ally", "ance", "ances", "ant", "ants", "ation",
    "ations", "ative", "ed", "ence", "ences", "ency", "ent", "ents", "er",
    "ers", "es", "ful", "fully", "ible", "ibly", "ing", "ings", "ion", "ions",
    "ise", "ised", "ises", "ising", "ise", "isation", "isations", "ize", "ized",
    "izes", "izing", "ization", "izations", "ity", "ities", "ive", "ively", "less",
    "ly", "ment", "ments", "ness", "or", "ors", "ous", "sion", "sions", "tion",
    "tions",
}
_PDF_HYPHEN_WRAP = re.compile(r"(?P<left>[A-Za-z])[-\u2010\u2011][ \t]*\n[ \t]*(?P<right>[A-Za-z]+)\b")


def repair_pdf_line_breaks(text: str) -> str:
    """Repair common PDF word-wrap artifacts without flattening paragraph layout."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")

    def replace(match: re.Match[str]) -> str:
        right = match.group("right")
        join = "" if right.casefold() in _WORD_ENDINGS else " "
        return match.group("left") + join + right

    return _PDF_HYPHEN_WRAP.sub(replace, text)


class DocumentParsingError(ValueError):
    def __init__(self, message: str, *, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ExtractedDocument:
    text: str
    warnings: list[str]
    page_count: int | None = None


def extract_resume_document(content: bytes, filename: str) -> ExtractedDocument:
    """Extract bounded text while preserving page/paragraph and table boundaries."""
    extension = Path(filename).suffix.lower()
    warnings: list[str] = []
    if not content:
        raise DocumentParsingError("The uploaded document is empty.")

    try:
        if extension == ".pdf":
            reader = PdfReader(BytesIO(content), strict=False)
            if not reader.pages:
                raise DocumentParsingError("The PDF contains no pages.")
            if len(reader.pages) > MAX_PDF_PAGES:
                raise DocumentParsingError(
                    f"PDF contains more than {MAX_PDF_PAGES} pages; split it into smaller files.",
                    status_code=413,
                )
            page_text: list[str] = []
            failed_pages = 0
            for page in reader.pages:
                try:
                    page_text.append((page.extract_text() or "").strip())
                except Exception:
                    failed_pages += 1
                    page_text.append("")
            if failed_pages:
                warnings.append(f"Text extraction failed on {failed_pages} PDF page(s).")
            text = repair_pdf_line_breaks("\n\n".join(page_text)).strip()
            if not text:
                raise DocumentParsingError(
                    "No selectable text was found in this PDF. It may be scanned or image-only; OCR is required before upload."
                )
            if any(not page.strip() for page in page_text):
                warnings.append("One or more PDF pages had no selectable text; those pages may require OCR.")
            page_count = len(reader.pages)
        elif extension == ".docx":
            with zipfile.ZipFile(BytesIO(content)) as archive:
                entries = archive.infolist()
                if len(entries) > MAX_DOCX_ARCHIVE_ENTRIES or sum(item.file_size for item in entries) > MAX_DOCX_UNCOMPRESSED_BYTES:
                    raise DocumentParsingError("The DOCX expands beyond the safe document size limit.", status_code=413)
                required_entries = {"[Content_Types].xml", "word/document.xml"}
                if not required_entries.issubset({item.filename for item in entries}):
                    raise DocumentParsingError("The uploaded ZIP file is not a valid DOCX document.")
            document = Document(BytesIO(content))
            blocks: list[str] = []
            headers: list[str] = []
            footers: list[str] = []
            for section in document.sections:
                for paragraph in section.header.paragraphs:
                    value = paragraph.text.strip()
                    if value and value not in headers:
                        headers.append(value)
                for paragraph in section.footer.paragraphs:
                    value = paragraph.text.strip()
                    if value and value not in footers:
                        footers.append(value)
            for block in document.element.body.iterchildren():
                if block.tag.endswith("}p"):
                    value = Paragraph(block, document).text.strip()
                    if value:
                        blocks.append(value)
                elif block.tag.endswith("}tbl"):
                    table = Table(block, document)
                    for row in table.rows:
                        cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                        if any(cells):
                            blocks.append(" | ".join(cells))
            blocks = headers + blocks + footers
            text = "\n\n".join(blocks).strip()
            page_count = None
            if not text:
                raise DocumentParsingError("The DOCX document contains no readable text.")
        else:
            raise DocumentParsingError("Only PDF and DOCX resumes are supported.", status_code=415)
    except DocumentParsingError:
        raise
    except Exception:
        raise DocumentParsingError(
            "The document is corrupted or could not be parsed. Upload a valid PDF or DOCX file."
        ) from None

    if len(text) > MAX_EXTRACTED_CHARACTERS:
        text = text[:MAX_EXTRACTED_CHARACTERS]
        warnings.append(
            f"Extracted text was limited to {MAX_EXTRACTED_CHARACTERS:,} characters for safe analysis."
        )
    return ExtractedDocument(text=text, warnings=warnings, page_count=page_count)

"""PDF ingestion: raw bytes -> cleaned pages -> overlapping chunks.

Every chunk is created from exactly one page. That is what makes the page
number in a citation trustworthy: a chunk can never straddle two pages.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field

import pymupdf

# all-MiniLM-L6-v2 ignores everything after 256 word pieces. English text
# averages a little over 4 characters per word piece, so 800 characters
# (roughly 180-200 word pieces) is embedded in full.
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150

# PDFs often store "fi" or "fl" as one ligature glyph. Left alone, a search
# for "fine-tuning" would never match a page that prints "fine" with one.
LIGATURES = str.maketrans(
    {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
)


class PDFError(Exception):
    """A PDF could not be used. The message is safe to show to the user."""


class UnsupportedFileError(PDFError):
    pass


class CorruptedPDFError(PDFError):
    pass


class EncryptedPDFError(PDFError):
    pass


class EmptyPDFError(PDFError):
    pass


class NoTextError(PDFError):
    pass


@dataclass
class Document:
    """A parsed PDF. `pages` maps the original 1-based page number to text."""

    doc_id: str
    filename: str
    page_count: int
    pages: dict[int, str]
    pages_without_text: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page: int
    text: str


def compute_doc_id(data: bytes) -> str:
    """Identify a document by its content, so a renamed copy is still a duplicate."""
    return hashlib.sha256(data).hexdigest()[:16]


def load_pdf(data: bytes, filename: str) -> Document:
    """Extract text page by page. Raises a PDFError subclass if unusable."""
    if not filename.lower().endswith(".pdf"):
        raise UnsupportedFileError(f"{filename} is not a PDF. Only .pdf files are supported.")
    if not data:
        raise EmptyPDFError(f"{filename} is an empty file (0 bytes).")
    # The PDF header must appear near the start of the file. This catches files
    # that were only renamed to .pdf.
    if b"%PDF-" not in data[:1024]:
        raise CorruptedPDFError(f"{filename} is not a valid PDF. It may be damaged or renamed.")

    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several unrelated types here
        raise CorruptedPDFError(f"{filename} could not be opened. It may be damaged.") from exc

    with pdf:
        if pdf.needs_pass:
            raise EncryptedPDFError(
                f"{filename} is password protected. Remove the password and upload it again."
            )
        if pdf.page_count == 0:
            raise EmptyPDFError(f"{filename} has no pages.")
        try:
            raw_pages = {
                number: _page_blocks(page) for number, page in enumerate(pdf, start=1)
            }
        except Exception as exc:
            raise CorruptedPDFError(f"{filename} could not be read. It may be damaged.") from exc

    # Word counts over the whole document help rejoin words split across lines.
    vocabulary = Counter(
        word
        for blocks in raw_pages.values()
        for block in blocks
        for word in re.findall(r"[a-z]+(?:-[a-z]+)*", block.lower())
    )
    cleaned = {n: _clean_page(blocks, vocabulary) for n, blocks in raw_pages.items()}
    pages = {n: text for n, text in cleaned.items() if text}
    if not pages:
        raise NoTextError(
            f"{filename} has no selectable text. It looks like a scan; run OCR on it first."
        )
    return Document(
        doc_id=compute_doc_id(data),
        filename=filename,
        page_count=len(cleaned),
        pages=pages,
        pages_without_text=[n for n, text in cleaned.items() if not text],
    )


def _page_blocks(page: pymupdf.Page) -> list[str]:
    """Return the text blocks (roughly paragraphs) of a page in reading order."""
    # Each block is (x0, y0, x1, y1, text, number, type); type 0 is text.
    return [b[4].translate(LIGATURES) for b in page.get_text("blocks") if b[6] == 0]


def _clean_page(blocks: list[str], vocabulary: Counter) -> str:
    paragraphs = []
    for block in blocks:
        text = re.sub(
            r"([A-Za-z]+)-\n\s*([a-z]+)", lambda m: _rejoin(m[1], m[2], vocabulary), block
        )
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            paragraphs.append(text)
    return "\n".join(paragraphs)


def _rejoin(left: str, right: str, vocabulary: Counter) -> str:
    """Undo a line-break hyphen: "transla-\\ntion" -> "translation".

    A hyphen at a line end may also be a real one ("task-\\nspecific"), so use
    whichever spelling the rest of the document uses more, and join by default.
    Abbreviations keep their hyphen ("CLS-\\ntoken").
    """
    joined, hyphenated = left + right, f"{left}-{right}"
    if len(left) > 1 and left.isupper():
        return hyphenated
    if vocabulary[hyphenated.lower()] > vocabulary[joined.lower()]:
        return hyphenated
    return joined


def chunk_document(
    document: Document,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split every page into chunks of whole sentences, at most chunk_size characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be at least 0 and smaller than chunk_size")

    return [
        Chunk(
            chunk_id=f"{document.doc_id}-p{page}-c{index}",
            doc_id=document.doc_id,
            filename=document.filename,
            page=page,
            text=text,
        )
        for page, page_text in document.pages.items()
        for index, text in enumerate(split_text(page_text, chunk_size, chunk_overlap), start=1)
    ]


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Pack sentences greedily; start each chunk with the tail of the previous one."""
    chunks: list[str] = []
    current: list[str] = []
    for sentence in _split_sentences(text, chunk_size):
        if current and _joined_length(current + [sentence]) > chunk_size:
            chunks.append(" ".join(current))
            current = _overlap_tail(current, chunk_overlap)
            # The overlap must not push the new sentence over the limit.
            while current and _joined_length(current + [sentence]) > chunk_size:
                current.pop(0)
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _split_sentences(text: str, max_length: int) -> list[str]:
    """Split on sentence ends and paragraph breaks; cut oversized pieces at spaces."""
    pieces = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(\[•])|\n+", text):
        sentence = sentence.strip()
        while len(sentence) > max_length:
            cut = sentence.rfind(" ", 1, max_length + 1)
            cut = cut if cut > 0 else max_length
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            pieces.append(sentence)
    return pieces


def _overlap_tail(sentences: list[str], limit: int) -> list[str]:
    """Return the last whole sentences that fit in `limit` characters."""
    tail: list[str] = []
    for sentence in reversed(sentences):
        if _joined_length([sentence] + tail) > limit:
            break
        tail.insert(0, sentence)
    return tail


def _joined_length(parts: list[str]) -> int:
    return sum(map(len, parts)) + len(parts) - 1


def render_page(data: bytes, page: int, highlight: str = "", zoom: float = 1.6) -> bytes:
    """Render one original page as PNG, marking the lines of `highlight` if found."""
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        pdf_page = pdf[page - 1]
        # Cleaned text differs from the raw PDF (hyphens, ligatures), so look for
        # short runs of words instead of the whole passage.
        words = highlight.split()
        for start in range(0, len(words), 5):
            run = " ".join(words[start : start + 5])
            if len(run) >= 15:
                hits = pdf_page.search_for(run)
                if hits:
                    pdf_page.add_highlight_annot(hits)
        return pdf_page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")

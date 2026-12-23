"""Tests for ingestion, retrieval, citations and error handling.

Run with `pytest`. Gemini is replaced by a stub that returns fixed replies, so
no API key is needed; everything else is the real code and embedding model.
"""

import sys
from pathlib import Path

import httpx2
import pymupdf
import pytest
from google.genai import errors

sys.path.insert(0, str(Path(__file__).parent.parent))

import rag_backend
from document_processor import (
    Chunk,
    CorruptedPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    NoTextError,
    UnsupportedFileError,
    chunk_document,
    load_pdf,
    render_page,
    split_text,
)
from rag_backend import (
    NOT_FOUND_MESSAGE,
    GeminiClient,
    GeminiError,
    InvalidAPIKeyError,
    MissingAPIKeyError,
    RateLimitError,
    Turn,
    answer_question,
    best_snippet,
    resolve_citations,
)
from retrieval import DocumentIndex, Embedder, SearchResult, reciprocal_rank_fusion, tokenize

HEAT_PUMP = [
    "A heat pump moves thermal energy from a cold place to a warm place. "
    "It needs far less electricity than a resistance heater.",
    "",
    "The refrigerant evaporates in the outdoor unit. The compressor model is XR-4417. "
    "Its rated coefficient of performance is 4.2.",
]
GARDEN = [
    "Tomatoes need at least six hours of sun every day. Water the soil, not the leaves.",
    "Compost improves soil structure. Turn the pile once a week to add oxygen.",
]


def make_pdf(pages, **save_options) -> bytes:
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=11)
    return pdf.tobytes(**save_options)


@pytest.fixture(scope="session")
def embedder():
    return Embedder()


@pytest.fixture
def index(embedder):
    index = DocumentIndex(embedder)
    index.add(load_pdf(make_pdf(HEAT_PUMP), "heatpump.pdf"))
    index.add(load_pdf(make_pdf(GARDEN), "garden.pdf"))
    return index


class StubGemini:
    """Returns the given replies in order and records the prompts it received."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, instructions, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


# --- ingestion --------------------------------------------------------------


def test_page_numbers_match_the_original_pdf():
    document = load_pdf(make_pdf(HEAT_PUMP), "heatpump.pdf")
    assert document.page_count == 3
    assert document.pages_without_text == [2]
    assert "XR-4417" in document.pages[3]  # page 3 stays page 3 although page 2 is blank


def test_chunks_carry_complete_metadata():
    chunks = chunk_document(load_pdf(make_pdf(HEAT_PUMP), "heatpump.pdf"), 100, 20)
    assert {c.page for c in chunks} == {1, 3}
    assert all(c.filename == "heatpump.pdf" and c.doc_id and c.text for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunk_size_and_overlap():
    text = " ".join(f"Sentence number {n} is here." for n in range(60))
    chunks = split_text(text, 200, 60)
    assert all(len(c) <= 200 for c in chunks)
    for previous, following in zip(chunks, chunks[1:]):
        assert following.split(". ")[0] in previous  # starts with the end of the last chunk
    assert all(f"number {n} " in " ".join(chunks) for n in range(60))  # nothing is lost


def test_text_without_spaces_is_still_split():
    chunks = split_text("x" * 1000, 300, 50)
    assert "".join(chunks) == "x" * 1000 and max(map(len, chunks)) <= 300


def test_invalid_chunk_settings():
    document = load_pdf(make_pdf(GARDEN), "garden.pdf")
    with pytest.raises(ValueError):
        chunk_document(document, 100, 100)


def test_line_break_hyphens_and_ligatures():
    text = "The transla-\ntion model needs \ufb01ne tuning. A translation has a CLS-\ntoken."
    pdf = pymupdf.open()
    pdf.new_page().insert_htmlbox(pymupdf.Rect(50, 50, 550, 300), text.replace("\n", "<br>"))
    page = load_pdf(pdf.tobytes(), "a.pdf").pages[1]
    assert "The translation model" in page and "fine tuning" in page
    assert "CLS-token" in page


@pytest.mark.parametrize(
    "data, filename, error",
    [
        (b"hello", "notes.txt", UnsupportedFileError),
        (b"", "empty.pdf", EmptyPDFError),
        (b"this is not a pdf", "renamed.pdf", CorruptedPDFError),
        (b"%PDF-1.7\n garbage", "broken.pdf", CorruptedPDFError),
        (make_pdf(["", ""]), "scan.pdf", NoTextError),
        (
            make_pdf(["secret"], encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x"),
            "locked.pdf",
            EncryptedPDFError,
        ),
    ],
)
def test_unusable_files_raise_clear_errors(data, filename, error):
    with pytest.raises(error, match=filename):
        load_pdf(data, filename)


def test_render_page_returns_png():
    assert render_page(make_pdf(HEAT_PUMP), 3, "The compressor model is XR-4417").startswith(
        b"\x89PNG"
    )


# --- embeddings, Chroma and BM25 --------------------------------------------


def test_embeddings_are_normalized_and_cached(embedder):
    first = embedder.embed(["a very specific sentence", "another one"])
    assert first.shape == (2, 384)
    assert abs((first[0] ** 2).sum() - 1) < 1e-5
    before = embedder.computed
    assert (embedder.embed(["a very specific sentence"])[0] == first[0]).all()
    assert embedder.computed == before


def test_chunks_and_metadata_are_stored_in_chroma(index):
    stored = index.collection.get(include=["metadatas", "documents", "embeddings"])
    assert len(stored["ids"]) == len(index.chunks)
    for chunk_id, metadata, text in zip(
        stored["ids"], stored["metadatas"], stored["documents"]
    ):
        chunk = index.chunks[chunk_id]
        assert (metadata["filename"], metadata["page"], text) == (
            chunk.filename, chunk.page, chunk.text
        )


def test_semantic_search_works_without_shared_words(index):
    best = index.semantic_search("How much light do my vegetables require?")[0].chunk
    assert (best.filename, best.page) == ("garden.pdf", 1)


def test_keyword_search_finds_exact_identifiers(index):
    results = index.keyword_search("XR-4417")
    assert [(r.chunk.filename, r.chunk.page) for r in results] == [("heatpump.pdf", 3)]


def test_reciprocal_rank_fusion_formula():
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert max(fused, key=fused.get) == "b"


def test_hybrid_search_has_no_duplicates_and_respects_top_k(index):
    results = index.search("soil and compost and energy", top_k=2)
    assert len(results) == 2
    assert len({r.chunk.chunk_id for r in results}) == 2


def test_unrelated_query_returns_nothing(index):
    assert index.search("Who won the 1998 football world cup?") == []
    assert index.search("   ") == []


def test_repeated_passages_are_returned_once(embedder):
    index = DocumentIndex(embedder)
    index.add(load_pdf(make_pdf(["Company confidential report header."] * 4), "same.pdf"))
    assert len(index.search("confidential report", top_k=4)) == 1


def test_tokenize_keeps_decimals():
    assert tokenize("The BLEU score is 28.4.") == ["bleu", "score", "28.4"]


# --- several documents ------------------------------------------------------


def test_duplicate_upload_is_ignored(index):
    data = make_pdf(["Unique text about lighthouses."])
    assert index.add(load_pdf(data, "one.pdf")) is True
    count = index.collection.count()
    # The same bytes under another name are still a duplicate.
    assert index.add(load_pdf(data, "two.pdf")) is False
    assert index.collection.count() == count


def test_same_filename_with_different_content_is_renamed(index):
    index.add(load_pdf(make_pdf(["A different garden guide about roses."]), "garden.pdf"))
    assert "garden (2).pdf" in {d.filename for d in index.documents.values()}
    assert index.search("roses")[0].chunk.filename == "garden (2).pdf"


def test_removed_document_is_gone_everywhere(index):
    doc_id = next(d.doc_id for d in index.documents.values() if d.filename == "heatpump.pdf")
    index.remove(doc_id)
    for mode in ("semantic", "keyword", "hybrid"):
        assert all(r.chunk.filename == "garden.pdf" for r in index.search("XR-4417 soil", 5, mode))
    assert index.collection.count() == len(index.chunks)


def test_sessions_are_isolated(index, embedder):
    assert DocumentIndex(embedder).search("tomatoes") == []


def test_rechunk_keeps_documents_and_reuses_embeddings(index, embedder):
    names = {d.filename for d in index.documents.values()}
    index.rechunk(80, 0)
    assert len(index.chunks) > 5 and {d.filename for d in index.documents.values()} == names
    before = embedder.computed
    index.rechunk(800, 150)
    assert embedder.computed == before  # the original chunks come from the cache


# --- answers and citations --------------------------------------------------


def test_citations_use_stored_metadata(index):
    gemini = StubGemini("The compressor is the XR-4417 [1].")
    answer = answer_question(gemini, index, "Which compressor model is used?")
    assert answer.found and len(answer.citations) == 1
    citation = answer.citations[0]
    assert (citation.chunk.filename, citation.chunk.page) == ("heatpump.pdf", 3)
    assert "XR-4417" in citation.snippet


def test_invented_citations_are_removed_and_the_rest_renumbered(index):
    reply = "Tomatoes need sun [2]. Compost helps [9]. Both are true [2, 1]."
    answer = answer_question(StubGemini(reply), index, "soil, sun and compost")
    assert answer.text == "Tomatoes need sun [1]. Compost helps. Both are true [1][2]."
    assert [c.number for c in answer.citations] == [1, 2]


def test_answer_not_in_documents(index):
    answer = answer_question(StubGemini("NOT_IN_DOCUMENTS"), index, "Who won the soil race?")
    assert answer.text == NOT_FOUND_MESSAGE
    assert not answer.found and answer.citations == []


def test_no_search_results_skips_gemini(embedder):
    gemini = StubGemini()
    answer = answer_question(gemini, DocumentIndex(embedder), "Anything?")
    assert not answer.found and gemini.prompts == []


def test_follow_up_is_rewritten_before_retrieval(index):
    gemini = StubGemini("How often should the compost pile be turned?", "Once a week [1].")
    history = [Turn("What does compost do?", "SECRET EARLIER ANSWER")]
    answer = answer_question(gemini, index, "How often should I turn it?", history)
    assert answer.standalone_question == "How often should the compost pile be turned?"
    assert (answer.citations[0].chunk.filename, answer.citations[0].chunk.page) == (
        "garden.pdf", 2
    )
    # History informs the rewrite but never reaches the answer prompt.
    assert "SECRET EARLIER ANSWER" in gemini.prompts[0]
    assert "SECRET EARLIER ANSWER" not in gemini.prompts[1]


def test_only_retrieved_chunks_are_sent(index):
    gemini = StubGemini("Six hours [1].")
    answer_question(gemini, index, "How many hours of sun do tomatoes need?", top_k=1)
    assert "six hours of sun" in gemini.prompts[0]
    assert "refrigerant" not in gemini.prompts[0]


# --- Gemini errors ----------------------------------------------------------


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        GeminiClient()


def api_error(code, message="failed"):
    return errors.APIError(code, {"error": {"code": code, "message": message, "status": "X"}})


@pytest.mark.parametrize(
    "failure, expected, calls",
    [
        (api_error(400, "API key not valid. Please pass a valid API key."), InvalidAPIKeyError, 1),
        (api_error(403), InvalidAPIKeyError, 1),
        (api_error(429), RateLimitError, 3),
        (api_error(503), GeminiError, 3),
        (api_error(404), GeminiError, 1),
        (httpx2.ConnectError("offline"), GeminiError, 3),
    ],
)
def test_gemini_failures_become_clear_errors(monkeypatch, failure, expected, calls):
    monkeypatch.setattr(rag_backend.time, "sleep", lambda seconds: None)
    client = GeminiClient(api_key="test")
    attempts = []

    def fail(**kwargs):
        attempts.append(kwargs)
        raise failure

    monkeypatch.setattr(client._client.models, "generate_content", fail)
    with pytest.raises(expected):
        client.generate("instructions", "prompt")
    assert len(attempts) == calls


def test_busy_model_falls_back_to_the_other(monkeypatch):
    monkeypatch.setattr(rag_backend.time, "sleep", lambda seconds: None)
    client = GeminiClient(api_key="test")
    outcomes = [api_error(503), type("Response", (), {"text": " fine "})()]
    models = []

    def flaky(**kwargs):
        models.append(kwargs["model"])
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(client._client.models, "generate_content", flaky)
    assert client.generate("instructions", "prompt") == "fine"
    assert models == [client.model, client.fallback]


def test_snippet_shows_the_sentence_with_the_answer():
    passage = (
        "SBERT adds a pooling operation to the output of BERT to derive a fixed sized embedding. "
        "We experiment with three pooling strategies: using the output of the CLS token, computing "
        "the mean of all output vectors, and computing a maximum over time of the output vectors. "
        "The default configuration is MEAN."
    )
    claim = "The default configuration for the pooling strategy in SBERT is MEAN"
    assert "The default configuration is MEAN." in best_snippet(passage, [claim], max_chars=200)


def test_citation_marker_does_not_affect_the_snippet():
    chunks = [Chunk(str(n), "d", "a.pdf", n, "Other text.") for n in (1, 2)]
    passage = "3 Model section. " + "It has many parts. " * 18 + "The default is MEAN."
    chunks.append(Chunk("3", "d", "a.pdf", 3, passage))
    _, citations = resolve_citations("MEAN [3].", [SearchResult(c, 1.0) for c in chunks])
    assert "MEAN" in citations[0].snippet

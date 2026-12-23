"""Streamlit interface. All document, search and answer logic lives in the other modules."""

from __future__ import annotations

import html
import logging
import os
import re

import streamlit as st
from dotenv import load_dotenv

from document_processor import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, PDFError
from document_processor import compute_doc_id, load_pdf, render_page
from rag_backend import Answer, GeminiClient, GeminiError, Turn, answer_question
from retrieval import DEFAULT_TOP_K, DocumentIndex, Embedder

load_dotenv()

MAX_QUESTIONS = 50  # per session, so one visitor cannot use up the shared free quota
SEARCH_MODES = {"hybrid": "Hybrid (meaning + keywords)", "semantic": "Semantic only (meaning)"}

STYLE = """
<style>
.block-container { max-width: 820px; padding-top: 3.5rem; }
[data-testid="stBottomBlockContainer"] { max-width: 820px; }
h1 { font-size: 2rem !important; }
[data-testid="stSidebarUserContent"] { padding-top: 1rem; }
.app-name { font-size: 1.25rem; font-weight: 600; line-height: 1.3; }
.app-about { color: #566573; font-size: .9rem; margin: .25rem 0 1rem; }
.doc-name { font-weight: 500; font-size: .92rem; overflow-wrap: anywhere; line-height: 1.35; }
.doc-meta { color: #566573; font-size: .82rem; }
.source { border-left: 3px solid #1F5FA8; padding: .1rem 0 .1rem .85rem; margin-top: .9rem; }
.source-title { font-weight: 600; font-size: .92rem; overflow-wrap: anywhere; }
.source-text { color: #3C4B59; font-size: .9rem; line-height: 1.5; margin-top: .2rem;
               overflow-wrap: anywhere; }
.note { color: #566573; font-size: .82rem; line-height: 1.45; }
</style>
"""

WELCOME = """
Upload one or more PDFs in the sidebar, then ask about them here.

- **Every answer shows its sources.** You get the file name, the page number and the passage,
  and you can open the page to check it.
- **Questions can span several documents**, and follow-ups like "explain its three types" work.
- **If the documents do not contain the answer, the app says so** instead of guessing.
"""


@st.cache_resource(show_spinner="Loading the embedding model. The first start takes a minute.")
def get_embedder() -> Embedder:
    return Embedder()


def get_api_key() -> str | None:
    """Read the key from Streamlit Secrets when deployed, or from .env locally."""
    try:
        return st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):  # no such secret, or no secrets file at all
        return os.getenv("GEMINI_API_KEY")


def init_state() -> None:
    state = st.session_state
    if "index" not in state:
        state.index = DocumentIndex(get_embedder())
        state.files = {}  # doc_id -> original PDF bytes, used to show cited pages
        state.messages = []  # {"question": str, "answer": Answer | None, "error": str | None}
        state.notices = []  # (kind, text) from the last upload
        state.uploader_key = 0
        state.asked = 0


# --- sidebar ----------------------------------------------------------------


def process_uploads(uploads: list) -> None:
    index: DocumentIndex = st.session_state.index
    notices = []
    for upload in uploads:
        data = upload.getvalue()
        try:
            existing = index.documents.get(compute_doc_id(data))
            if existing:
                notices.append(
                    ("info", f"{upload.name} is already uploaded as {existing.filename}.")
                )
                continue
            with st.spinner(f"Reading {upload.name}"):
                document = load_pdf(data, upload.name)
                index.add(document)
            st.session_state.files[document.doc_id] = data
            if document.pages_without_text:
                pages = ", ".join(map(str, document.pages_without_text[:10]))
                more = "…" if len(document.pages_without_text) > 10 else ""
                notices.append(
                    ("warning", f"{document.filename}: no selectable text on page {pages}{more}. "
                                "Those pages cannot be searched.")
                )
        except PDFError as exc:
            notices.append(("error", str(exc)))
        except Exception:
            logging.exception("Failed to process an uploaded file")
            notices.append(("error", f"{upload.name} could not be processed."))
    st.session_state.notices = notices


def show_documents() -> None:
    index: DocumentIndex = st.session_state.index
    if not index.documents:
        return
    st.markdown("**Documents**")
    for doc_id, document in list(index.documents.items()):
        name, button = st.columns([4, 1.6], vertical_alignment="center")
        unit = "page" if document.page_count == 1 else "pages"
        name.markdown(
            f'<div class="doc-name">{html.escape(document.filename)}</div>'
            f'<div class="doc-meta">{document.page_count} {unit}</div>',
            unsafe_allow_html=True,
        )
        if button.button("Remove", key=f"remove-{doc_id}", type="tertiary"):
            index.remove(doc_id)
            st.session_state.files.pop(doc_id, None)
            st.session_state.notices = []
            st.rerun()


def show_settings() -> tuple[str, int]:
    index: DocumentIndex = st.session_state.index
    with st.expander("Search settings"):
        mode = st.radio("Search method", list(SEARCH_MODES), format_func=SEARCH_MODES.get)
        top_k = st.slider("Passages per question", 2, 12, DEFAULT_TOP_K)
        with st.form("chunking", border=False):
            size = st.number_input("Chunk size (characters)", 200, 2000, DEFAULT_CHUNK_SIZE, 100)
            overlap = st.number_input("Chunk overlap", 0, 500, DEFAULT_CHUNK_OVERLAP, 50)
            if st.form_submit_button("Apply chunking", width="stretch"):
                if overlap >= size:
                    st.error("The overlap must be smaller than the chunk size.")
                elif (size, overlap) != (index.chunk_size, index.chunk_overlap):
                    with st.spinner("Indexing the documents again"):
                        index.rechunk(int(size), int(overlap))
    return mode, top_k


def show_sidebar() -> tuple[str, int]:
    state = st.session_state
    with st.sidebar:
        st.markdown(
            '<div class="app-name">PDF Intelligence</div>'
            '<div class="app-about">Ask questions about your PDFs and check every answer '
            "against the page it came from.</div>",
            unsafe_allow_html=True,
        )
        uploads = st.file_uploader(
            "Upload PDFs", type="pdf", accept_multiple_files=True, key=f"up-{state.uploader_key}"
        )
        if uploads:
            process_uploads(uploads)
            # A new key empties the uploader. Otherwise a removed document would
            # be added again on the next rerun.
            state.uploader_key += 1
            st.rerun()
        for kind, text in state.notices:
            getattr(st, kind)(text)
        show_documents()
        settings = show_settings()
        if state.messages and st.button("Clear conversation", width="stretch"):
            state.messages = []
            st.rerun()
        st.markdown(
            '<div class="note">Files stay in memory for this session only. The passages that match '
            "your question are sent to Google Gemini to write the answer.</div>",
            unsafe_allow_html=True,
        )
    return settings


# --- chat -------------------------------------------------------------------


def show_answer(answer: Answer, key: int) -> None:
    # A "$" before a digit is a price. Other "$" signs may enclose a formula.
    st.markdown(re.sub(r"\$(?=\d)", r"\\$", answer.text))
    if answer.found and not answer.citations:
        st.warning("This answer came without a source reference. Check it before relying on it.")
    if answer.citations:
        st.markdown("**Sources**")
    for citation in answer.citations:
        chunk = citation.chunk
        st.markdown(
            f'<div class="source"><div class="source-title">[{citation.number}] '
            f"{html.escape(chunk.filename)} – Page {chunk.page}</div>"
            f'<div class="source-text">{html.escape(citation.snippet)}</div></div>',
            unsafe_allow_html=True,
        )
        data = st.session_state.files.get(chunk.doc_id)
        if data and st.toggle(f"Show page {chunk.page}", key=f"page-{key}-{citation.number}"):
            st.image(render_page(data, chunk.page, citation.snippet))
    if answer.results:
        with st.expander("How the passages were found"):
            if answer.standalone_question != st.session_state.messages[key]["question"]:
                st.markdown(f"Searched for: *{html.escape(answer.standalone_question)}*")
            st.dataframe(
                [
                    {
                        "Document": r.chunk.filename,
                        "Page": r.chunk.page,
                        "Rank by meaning": r.semantic_rank,
                        "Rank by keywords": r.keyword_rank,
                        "Passage": r.chunk.text,
                    }
                    for r in answer.results
                ],
                hide_index=True,
            )


def ask(question: str, mode: str, top_k: int) -> dict:
    """Answer one question and return the chat message to store."""
    state = st.session_state
    message = {"question": question, "answer": None, "error": None}
    if state.asked >= MAX_QUESTIONS:
        message["error"] = "You have reached the question limit for this session."
        return message
    state.asked += 1
    # Unanswered questions are left out: "not found" says nothing about the topic.
    history = [
        Turn(m["answer"].standalone_question, m["answer"].text)
        for m in state.messages
        if m["answer"] and m["answer"].found
    ]
    try:
        client = GeminiClient(get_api_key())
        message["answer"] = answer_question(client, state.index, question, history, top_k, mode)
    except GeminiError as exc:
        message["error"] = str(exc)
    except Exception:
        logging.exception("Failed to answer a question")
        message["error"] = "Something went wrong while answering. Please try again."
    return message


def main() -> None:
    st.set_page_config(page_title="PDF Intelligence", page_icon=":material/description:")
    st.markdown(STYLE, unsafe_allow_html=True)
    init_state()
    mode, top_k = show_sidebar()
    state = st.session_state
    has_documents = bool(state.index.documents)

    if not state.messages:
        st.title("Ask your PDFs")
        st.markdown(WELCOME)
        if has_documents:
            st.markdown("Your documents are ready. Type a question below.")

    for key, message in enumerate(state.messages):
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(message["question"].replace("$", r"\$"))
        with st.chat_message("assistant", avatar=":material/description:"):
            if message["error"]:
                st.error(message["error"])
            else:
                show_answer(message["answer"], key)

    question = st.chat_input(
        "Ask a question about your documents" if has_documents else "Upload a PDF to start",
        disabled=not has_documents,
        max_chars=1000,
    )
    if question and question.strip():
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(question.replace("$", r"\$"))
        with st.chat_message("assistant", avatar=":material/description:"):
            with st.spinner("Searching the documents and writing an answer"):
                state.messages.append(ask(question.strip(), mode, top_k))
        st.rerun()


main()

"""Measure retrieval and answer quality, comparing semantic-only with hybrid search.

    python evaluation.py              retrieval metrics (no API key needed)
    python evaluation.py --answers    also generate and grade answers with Gemini

The four test papers are downloaded from arXiv on the first run and checked
against known hashes, so everyone evaluates exactly the same files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

from document_processor import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, Chunk, load_pdf
from retrieval import DEFAULT_TOP_K, DocumentIndex, Embedder

DATA_DIR = Path(__file__).parent / "evaluation_data"
QUESTIONS_FILE = DATA_DIR / "evaluation_questions.json"
PDF_DIR = DATA_DIR / "pdfs"
RESULTS_FILE = DATA_DIR / "results.json"
ANSWERS_FILE = DATA_DIR / "answers.json"
KS = (1, 3, 5, 8)
MODES = ("semantic", "keyword", "hybrid")
ANSWER_MODES = ("semantic", "hybrid")

JUDGE_INSTRUCTIONS = """\
You grade answers to questions about research papers. Compare the given answer with the \
reference answer. Extra correct detail is fine; ignore style and citation markers.
Reply with one word:
CORRECT if it contains every key point of the reference and contradicts none of them,
PARTIAL if it contains some key points and contradicts none,
WRONG otherwise."""
JUDGE_MODEL = "gemini-3.6-flash"  # stronger than the model that writes the answers
JUDGE_POINTS = {"CORRECT": 1.0, "PARTIAL": 0.5, "WRONG": 0.0}


# --- data -------------------------------------------------------------------


def load_dataset() -> tuple[list[dict], list[dict]]:
    data = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    return data["documents"], data["questions"]


def fetch_pdf(document: dict) -> bytes:
    """Return a test paper, downloading it from arXiv if it is not on disk yet."""
    path = PDF_DIR / document["filename"]
    if not path.exists():
        url = f"https://arxiv.org/pdf/{document['arxiv_id']}"
        print(f"Downloading {document['title']} from {url}")
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        PDF_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != document["sha256"]:
        print(f"Warning: {path.name} differs from the version the questions were written for.")
    return data


def build_index(documents: list[dict], chunk_size: int, chunk_overlap: int) -> DocumentIndex:
    index = DocumentIndex(Embedder(), chunk_size, chunk_overlap)
    for document in documents:
        index.add(load_pdf(fetch_pdf(document), document["filename"]))
    return index


# --- relevance --------------------------------------------------------------


def _normalize(text: str) -> str:
    """Keep only letters and digits, so spacing and hyphenation cannot matter."""
    return re.sub(r"[\W_]+", "", text.lower())


def supports(chunk: Chunk, source: dict) -> bool:
    """A chunk supports a fact if it is on the right page and contains the quote."""
    return (
        chunk.filename == source["document"]
        and chunk.page == source["page"]
        and _normalize(source["quote"]) in _normalize(chunk.text)
    )


def supported_facts(chunk: Chunk, question: dict) -> set[int]:
    """Which of the question's facts this chunk supports.

    `evidence` is a list of facts, and each fact is a list of alternative places
    in the papers where it is stated.
    """
    return {
        n
        for n, alternatives in enumerate(question["evidence"])
        if any(supports(chunk, source) for source in alternatives)
    }


def check_dataset(questions: list[dict], index: DocumentIndex) -> list[str]:
    """Report facts that no chunk contains: a wrong page or quote, or a split quote."""
    return [
        f"{q['id']}: {source['document']} p.{source['page']}: {source['quote']!r}"
        for q in questions
        for alternatives in q["evidence"]
        for source in alternatives
        if not any(supports(chunk, source) for chunk in index.chunks.values())
    ]


# --- retrieval metrics ------------------------------------------------------


def score_ranking(chunks: list[Chunk], question: dict) -> dict[str, float]:
    facts = [supported_facts(chunk, question) for chunk in chunks]
    needed = len(question["evidence"])
    scores = {}
    for k in KS:
        # Recall@K: share of the needed facts found in the top K. With one fact
        # per question, as in most of the dataset, this is 1 or 0.
        scores[f"recall@{k}"] = len(set().union(*facts[:k])) / needed
        # Precision@K: share of the K slots filled with a supporting chunk.
        scores[f"precision@{k}"] = sum(bool(f) for f in facts[:k]) / k
    first = next((rank for rank, f in enumerate(facts, start=1) if f), None)
    scores["mrr"] = 1 / first if first else 0.0
    return scores


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def evaluate_retrieval(index: DocumentIndex, questions: list[dict]) -> dict:
    answerable = [q for q in questions if q["evidence"]]
    per_question = {
        mode: {
            q["id"]: score_ranking(
                [r.chunk for r in index.search(q["question"], top_k=max(KS), mode=mode)], q
            )
            for q in answerable
        }
        for mode in MODES
    }

    def average(mode: str, group: list[dict]) -> dict[str, float]:
        rows = [per_question[mode][q["id"]] for q in group]
        return {name: round(mean(r[name] for r in rows), 4) for name in rows[0]}

    styles = sorted({q["style"] for q in answerable})
    return {
        "questions": len(answerable),
        "overall": {mode: average(mode, answerable) for mode in MODES},
        "by_style": {
            style: {
                "questions": sum(q["style"] == style for q in answerable),
                **{m: average(m, [q for q in answerable if q["style"] == style]) for m in MODES},
            }
            for style in styles
        },
        "per_question": per_question,
    }


# --- answer metrics ---------------------------------------------------------


def load_records(settings: dict) -> dict:
    """Return saved answers if they were made with the same settings."""
    saved = json.loads(ANSWERS_FILE.read_text(encoding="utf-8")) if ANSWERS_FILE.exists() else {}
    return saved["records"] if saved.get("settings") == settings else {}


def save_records(settings: dict, records: dict) -> None:
    content = {"settings": settings, "records": records}
    ANSWERS_FILE.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")


def generate_answers(index: DocumentIndex, questions: list[dict], top_k: int, delay: float):
    """Answer every question, then grade the answers.

    Each step is saved, so a run that hits the usage limit can be continued. No
    fallback model is used, because all answers must come from the same model.
    """
    from rag_backend import ANSWER_INSTRUCTIONS, GeminiClient, answer_question

    writer = GeminiClient(fallback=None, attempts=5)
    judge = GeminiClient(model=JUDGE_MODEL, fallback=None, attempts=5)
    settings = {"model": writer.model, "judge_model": judge.model, "top_k": top_k,
                "chunk_size": index.chunk_size, "chunk_overlap": index.chunk_overlap,
                "prompt": hashlib.sha256(ANSWER_INSTRUCTIONS.encode()).hexdigest()[:8]}
    records = load_records(settings)

    jobs = [(f"{mode}/{q['id']}", mode, q) for mode in ANSWER_MODES for q in questions]
    for key, mode, q in jobs:
        if key in records:
            continue
        print(f"Answering {key}", flush=True)
        answer = answer_question(writer, index, q["question"], top_k=top_k, mode=mode)
        records[key] = {
            "question": q["question"],
            "expected": q["expected_answer"],
            "answer": answer.text,
            "found": answer.found,
            "judge": None,
            "citations": [
                {"filename": c.chunk.filename, "page": c.chunk.page, "chunk_id": c.chunk.chunk_id}
                for c in answer.citations
            ],
        }
        save_records(settings, records)
        time.sleep(delay)

    for key, _, q in jobs:
        record = records[key]
        if record["judge"] or not q["evidence"]:
            continue
        if not record["found"]:
            record["judge"] = "WRONG"  # the papers do contain an answer
            continue
        print(f"Grading {key}", flush=True)
        verdict = judge.generate(
            JUDGE_INSTRUCTIONS,
            f"Question: {q['question']}\n\nReference answer: {q['expected_answer']}"
            f"\n\nAnswer to grade: {record['answer']}",
        ).strip(" .*").upper()
        if verdict not in JUDGE_POINTS:
            sys.exit(f"Unexpected verdict for {key}: {verdict}")
        record["judge"] = verdict
        save_records(settings, records)
        time.sleep(delay)
    save_records(settings, records)
    return settings, records


def score_answers(index: DocumentIndex, questions: list[dict], records: dict) -> dict:
    summary = {}
    for mode in ANSWER_MODES:
        judged, facts_present, cited_right, declined = [], [], [], []
        for q in questions:
            record = records[f"{mode}/{q['id']}"]
            if not q["evidence"]:
                declined.append(not record["found"])
                continue
            judged.append(JUDGE_POINTS[record["judge"]])
            answer = record["answer"].lower()
            facts_present.append(
                all(any(o.lower() in answer for o in options) for options in q["key_facts"])
            )
            # At least one cited chunk must contain the expected evidence, and
            # every fact of a multi-part question needs such a citation.
            covered = set().union(
                *(supported_facts(index.chunks[c["chunk_id"]], q) for c in record["citations"])
            )
            cited_right.append(len(covered) == len(q["evidence"]))
        summary[mode] = {
            "answer_correctness_llm_judge": round(mean(judged), 4),
            "answer_correctness_key_facts": round(mean(facts_present), 4),
            "citation_correctness": round(mean(cited_right), 4),
            "unanswerable_declined": round(mean(declined), 4),
        }
    return summary


# --- output -----------------------------------------------------------------


def markdown_table(rows: dict[str, dict[str, float]], columns: list[str], first: str) -> str:
    lines = [f"| {first} | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for name, values in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{values[c]:.3f}" for c in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--answers", action="store_true", help="also evaluate Gemini answers")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="chunks per answer")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--delay", type=float, default=6.0,
                        help="seconds between Gemini calls, to stay within the free tier")
    args = parser.parse_args()

    documents, questions = load_dataset()
    index = build_index(documents, args.chunk_size, args.chunk_overlap)
    print(f"{len(documents)} documents, {len(index.chunks)} chunks, {len(questions)} questions")
    for problem in check_dataset(questions, index):
        print(f"Warning: no chunk contains the evidence for {problem}")

    retrieval = evaluate_retrieval(index, questions)
    results = {
        "settings": {"chunk_size": args.chunk_size, "chunk_overlap": args.chunk_overlap,
                     "chunks": len(index.chunks)},
        "retrieval": retrieval,
    }
    columns = ["mrr"] + [f"recall@{k}" for k in KS] + [f"precision@{k}" for k in KS]
    print(f"\nRetrieval, {retrieval['questions']} answerable questions\n")
    print(markdown_table(retrieval["overall"], columns, "Search"))
    for style, group in retrieval["by_style"].items():
        print(f"\n{style}, {group['questions']} questions\n")
        print(markdown_table({m: group[m] for m in MODES}, columns, "Search"))

    if args.answers:
        from dotenv import load_dotenv

        from rag_backend import GeminiError

        load_dotenv()
        print("\nGenerating answers with Gemini")
        try:
            settings, records = generate_answers(index, questions, args.top_k, args.delay)
        except GeminiError as exc:
            sys.exit(f"\nStopped: {exc}\nFinished answers are saved. Run again to continue.")
        results["answers"] = {**settings, **score_answers(index, questions, records)}
        rows = {mode: results["answers"][mode] for mode in ANSWER_MODES}
        print(f"\nAnswers, {settings['model']}, top {args.top_k} chunks\n")
        print(markdown_table(rows, list(rows["hybrid"]), "Search"))

    RESULTS_FILE.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {RESULTS_FILE.relative_to(Path(__file__).parent)}")


if __name__ == "__main__":
    main()

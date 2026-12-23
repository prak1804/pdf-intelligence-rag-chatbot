# PDF Intelligence

A chatbot that answers questions about your PDFs and shows the exact page each answer came from. It is a complete Retrieval-Augmented Generation (RAG) pipeline written in plain Python, without LangChain or LlamaIndex, so every step can be read and explained.

<!-- DEPLOYMENT -->

![An answer with its source](assets/screenshots/answer.png)

## The problem

Finding one fact in a long report or paper is slow. A general chatbot is fast, but it can invent an answer and cannot tell you where it came from. This project searches the documents first, lets the language model use only the passages it found, and links every statement to a file and page that you can open and check.

## Features

- Upload one or several PDFs, and ask questions across all of them.
- Hybrid search: semantic search in ChromaDB combined with BM25 keyword search.
- Page-level citations with file name, page number and passage. The original page can be shown with the passage highlighted.
- Follow-up questions such as "explain its three types".
- An explicit "not found" reply when the documents do not contain the answer.
- A view of how each passage was found, with its rank in both searches.
- A reproducible evaluation that compares semantic, keyword and hybrid search.
- Clear messages for empty, damaged, scanned, password-protected and duplicate files, and for API key and rate limit problems.

## Screenshots

**The cited page with the passage highlighted**

![Highlighted page](assets/screenshots/source_page.png)

**A follow-up question, and how its passages were found**

![Follow-up question](assets/screenshots/follow_up.png)

**A question the documents do not answer**

![Not found](assets/screenshots/not_found.png)

## Technology

| Part | Tool |
|---|---|
| Interface and hosting | Streamlit, Streamlit Community Cloud |
| PDF text extraction | PyMuPDF |
| Embeddings | Sentence Transformers, `all-MiniLM-L6-v2` |
| Vector search | ChromaDB |
| Keyword search | BM25 (`rank-bm25`) |
| Answers and question rewriting | Google Gemini API |

## Architecture

![Architecture](assets/architecture.png)

```
app.py                  Streamlit interface only
document_processor.py   PDF -> pages -> chunks
retrieval.py            embeddings, ChromaDB, BM25, rank fusion
rag_backend.py          question rewriting, prompt, Gemini, citations
evaluation.py           retrieval and answer metrics
evaluation_data/        questions and results
tests/                  automated tests
```

## How it works

### 1. Ingestion

PyMuPDF reads the text page by page, and page numbers start at 1 as in a PDF viewer. The text is then cleaned: words split across lines are rejoined ("transla-tion" becomes "translation") and ligature characters are replaced, because otherwise a search for "fine-tuning" would miss pages that print "fi" as a single glyph. A document is identified by a hash of its content, so uploading the same file twice does nothing, even under another name.

### 2. Chunking

Each page is split into chunks of whole sentences, up to 800 characters, and each chunk repeats up to 150 characters from the end of the previous one.

- **Why 800 characters?** The embedding model ignores everything after 256 word pieces. 800 characters of English is about 200 word pieces, so chunks are normally embedded in full.
- **Why overlap?** A fact at a chunk boundary would otherwise lose its context.
- **Why never across pages?** A chunk then has exactly one page number, which keeps citations exact.

### 3. Embeddings and semantic search

`all-MiniLM-L6-v2` turns each chunk into 384 numbers, so that texts with similar meaning get similar vectors. ChromaDB stores the vectors with the text and metadata, and returns the chunks closest to the question by cosine similarity. This finds passages that use different words from the question. Embeddings are cached by text, so unchanged content is not computed again.

### 4. Keyword search with BM25

BM25 scores chunks by the question words they contain. Rare words count more, repeated words count less each time, and long chunks are penalized. It is strong where embeddings are weak: names, codes, numbers and abbreviations.

### 5. Reciprocal Rank Fusion

Cosine similarities and BM25 scores are on different scales, so adding them makes little sense. Reciprocal Rank Fusion (RRF) uses only the positions:

```
score(chunk) = 1 / (60 + rank in semantic search) + 1 / (60 + rank in keyword search)
```

A chunk that both searches rank well rises to the top. The constant 60 comes from the [original paper](https://dl.acm.org/doi/10.1145/1571941.1572114) and was not tuned here.

### 6. Follow-up questions

Gemini rewrites a follow-up into a standalone question using the last three turns, and that question is used for the search. The history is used only for this step. The answer prompt contains the question and the retrieved passages, so an earlier answer can never act as evidence.

### 7. Answers and citations

Gemini receives the numbered passages with instructions to use nothing else, to cite passages as `[1]`, and to return a fixed token if the answer is not there. The program then replaces each marker with the file name and page stored with that chunk. The model never writes a page number itself, and markers that point to no passage are removed.

## Evaluation

The test set has 46 questions about four papers: [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [BERT](https://arxiv.org/abs/1810.04805), [Sentence-BERT](https://arxiv.org/abs/1908.10084) and [RAG](https://arxiv.org/abs/2005.11401). 40 questions can be answered from the papers. Of these, 18 use the paper's exact terms and 22 are paraphrased. The other 6 have no answer in the papers and test whether the app admits it.

Each question has an expected answer and the page and quote that support it. A retrieved chunk counts as relevant only if it is on that page and contains the quote.

- **Recall@K**: share of the needed facts found in the top K chunks.
- **Precision@K**: share of the top K chunks that contain a needed fact. Most questions have one to three such chunks, so this cannot come close to 1 at K = 5.
- **MRR**: average of 1 / position of the first relevant chunk.

### Retrieval results

<!-- RETRIEVAL -->
347 chunks, 40 answerable questions:

| Search | MRR | Recall@1 | Recall@3 | Recall@5 | Recall@8 | Precision@5 |
|---|---|---|---|---|---|---|
| Semantic only | 0.559 | 0.375 | 0.762 | 0.787 | 0.812 | 0.220 |
| BM25 only | **0.652** | **0.525** | 0.733 | 0.783 | **0.846** | 0.225 |
| Hybrid | 0.604 | 0.425 | **0.787** | **0.838** | 0.838 | **0.230** |

Recall@5 by question type:

| Search | Exact terms (18) | Paraphrased (22) |
|---|---|---|
| Semantic only | 0.833 | 0.750 |
| BM25 only | 0.889 | 0.697 |
| Hybrid | 0.944 | 0.750 |

What this shows:

- Hybrid search beats semantic search on every measure in the first table. The app passes five chunks to Gemini, so Recall@5 matters most: it rises from 0.787 to 0.838.
- The gain is small in absolute terms. At K = 5, hybrid search finds more on 3 questions, less on 1, and the same on 36. With 40 questions this is an indication, not proof.
- BM25 alone puts a relevant chunk first more often. These papers are full of distinctive terms, which suits it. At K = 5 it is the weakest of the three on paraphrased questions.
- Going from 5 to 8 chunks does not help hybrid search here, so the default is 5.

### Answer results

<!-- ANSWERS -->
`gemini-3.5-flash-lite` answered all 46 questions twice, once with the top five chunks of semantic search and once with those of hybrid search:

| Search | Answer correctness (graded by Gemini) | Answers with all key facts (text match) | Citation correctness | Unanswerable questions declined |
|---|---|---|---|---|
| Semantic only | 0.787 | 0.750 | 0.775 | 6 of 6 |
| Hybrid | **0.863** | **0.850** | **0.825** | 6 of 6 |

- **Answer correctness**: a second model, `gemini-3.1-flash-lite`, compares each answer with the reference. Correct counts 1, partly correct 0.5, wrong 0.
- **Citation correctness**: share of the 40 answerable questions where the cited chunks contain the evidence for every needed fact.

What this shows:

- Better retrieval gave better answers. With hybrid search, 4 of the 40 answerable questions got a "not found" reply, against 6 with semantic search. In these cases search had not found the needed passage, or not all of them.
- All 80 graded answers were also read against the references during development, with AI assistance. In the hybrid answers this found two grades that were too generous. In q18 the main answer is right, but the answer goes on to label scores from the paper's development set as test scores. In q39 only half of the comparison is answered. Counting both as partly correct gives 0.838 instead of 0.863.

Every answer, citation and grade is in [`evaluation_data/answers.json`](evaluation_data/answers.json).

### Limits of this evaluation

- The questions were written for this project with AI assistance, and four machine learning papers do not represent all PDFs.
- After a first run, the top five results of all three methods were reviewed, and passages that did state the answer but had not been labelled were added as evidence. The labels treat all methods alike, but may still be incomplete.
- Gemini grades answers that Gemini wrote, and the grader is a small model, because the larger ones were overloaded on the free tier. As the two cases above show, it can be too lenient. The text match does not depend on a model, but it can be too strict or miss a wrong statement.
- The answers come from one run. Another run can give slightly different results.

## Run it locally

You need Python 3.12 or 3.13 and a free [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/prak1804/pdf-intelligence-rag-chatbot.git
cd pdf-intelligence-rag-chatbot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Open `.env`, add your key, and start the app:

```bash
streamlit run app.py
```

The first start downloads the embedding model (about 90 MB).

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Required to generate answers |
| `GEMINI_MODEL` | Optional. The default is `gemini-3.5-flash-lite`, with `gemini-3.6-flash` as a fallback when it is busy |
| `EMBEDDING_MODEL_PATH` | Optional. A local copy of the embedding model, for offline use |

Tests and evaluation:

```bash
pip install pytest && pytest          # no API key needed
python evaluation.py                  # retrieval metrics, no API key needed
python evaluation.py --answers        # also grades Gemini's answers
```

## Deploy on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and choose **Create app**.
2. Select this repository, branch `main` and file `app.py`.
3. Under **Advanced settings**, choose Python 3.12 and add this secret:
   ```toml
   GEMINI_API_KEY = "your-key"
   ```
4. Choose **Deploy**.

## Privacy and security

- The API key is read from `.env` or Streamlit Secrets. Both files are in `.gitignore`.
- Uploaded files are kept in memory, separately for each session, and are not written to disk by the app.
- The passages that match a question are sent to the Gemini API. On Google's free tier, prompts may be used to improve its products, so do not upload confidential documents.
- The prompt tells the model to ignore instructions inside documents. This lowers the risk of prompt injection but does not remove it.

## Limitations and next steps

- Scanned PDFs need OCR first. Images and charts are not read.
- Tables are extracted as plain text, so questions about single cells can fail or mix up columns.
- A question that combines topics from several documents is searched as one query, so passages for one part can be missed. Asking the parts separately works better.
- `all-MiniLM-L6-v2` works best in English.
- Documents are gone when the session ends.
- A cross-encoder that re-ranks the merged results is the most promising next step, because the right chunk is often retrieved but not ranked first.

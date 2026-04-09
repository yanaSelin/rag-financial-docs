# Financial Document Analyst

> **RAG over SEC 10-K filings** — hybrid search, access control, automatic charts, LLM-judge evaluation.
> Built with LangChain + ChromaDB + Azure OpenAI.

---

## Results

| Metric | Target | Result |
|--------|--------|--------|
| Recall@5 | ≥ 0.60 | **0.632** — +200% vs bare semantic baseline (0.211) |
| Faithfulness (DeepEval) | ≥ 0.90 | **0.956** |
| Answer Relevancy (DeepEval) | ≥ 0.90 | **0.987** |
| Contextual Precision (DeepEval) | — | 0.520 |

*n=19, temperature=0. FinanceBench golden set filtered to 5 companies × FY2021/2022.*

**Reading the numbers:**

- **Recall@5 (0.632)** — the score is bounded by the evaluation methodology: FinanceBench records a single evidence page per question, but financial answers often span multiple pages (e.g. a number cited in MD&A that originates on an income statement page). A miss in Recall@5 does not necessarily mean retrieval failed — the system may have returned a valid supporting page that isn't the labeled one.
- **Contextual Precision (0.520)** — financial Q&A regularly requires computed values (YoY change, margin ratios) that combine data from multiple chunks. When the answer synthesizes across chunks rather than quoting one verbatim, the most "relevant" chunk is ambiguous to the judge, which depresses precision scores.
- **Faithfulness + Answer Relevancy (0.956 / 0.987)** — the answer LLM stays grounded in retrieved context and addresses the question directly. These are near-ceiling even on questions where retrieval misses the labeled page, confirming that answer quality is not the bottleneck.

---

## What It Does

Answers natural-language questions over SEC 10-K annual reports for **3M, Coca-Cola, PepsiCo, Verizon, Corning** (FY2021/2022). Retrieves cited evidence, renders charts from structured numeric answers, and enforces per-role company access at the vector DB level.

---

## Architecture Highlights

**Retrieval**
- Hybrid BM25 + semantic search with RRF (k=60) — both legs scoped to the same company/year to eliminate cross-company noise
- HyDE query expansion: hypothetical 10-K passage embedded instead of the raw question
- LLM section routing (MD&A, income statement, notes…) as ChromaDB pre-filter — same LLM call as HyDE, zero extra cost

**Ingest**
- LLM TOC classification (1 call/doc) assigns accurate section metadata; supplementary page-header scan upgrades broad labels to specific statement types
- Table summarization: topical prose summaries (which metrics appear and why) — enables semantic retrieval of dense income statements; raw markdown passed to the answer LLM for exact numbers
- Chart/image extraction at ingest via Azure OpenAI — zero query-time overhead

**Corpus management**
- Blue-green version swap via `data/versions.json` — incremental upsert/delete, no full index rebuild
- Access control enforced at ChromaDB pre-filter level — no unauthorized chunk reaches the LLM

**Evaluation**
- Recall@5: evidence page in top-5 retrieved chunks (FinanceBench paper standard)
- Faithfulness + Answer Relevancy + Contextual Precision via DeepEval LLM-judge routed through the same Azure OpenAI endpoint

---

## Lessons Learned

- **Corpus and filter scope** were the biggest levers. BM25 without company/year scoping introduced cross-company noise that hurt recall — scoping both legs to the same company/year eliminated this.
- **Table summarization** was the largest single retrieval improvement. Raw tables have no natural-language signal — topical prose summaries make dense income statements semantically retrievable.
- **LLM TOC classification** over regex fixed the root cause of section routing failures. Regex propagation silently assigned certification pages to MD&A; one LLM call per document at ingest corrected section labels across the board.
- **Answer quality is not the bottleneck.** Faithfulness and Answer Relevancy are near-ceiling even when retrieval misses. The remaining gap is a retrieval problem: MD&A narrative consistently outranks financial statement tables in embedding space.

---

## Dataset

- **PDFs**: [FinanceBench GitHub](https://github.com/patronus-ai/financebench/tree/main/pdfs) — SEC 10-K filings (2021/2022) for 3M, COCACOLA, PEPSICO, VERIZON, CORNING
- **Golden Q&A**: [PatronusAI/financebench](https://huggingface.co/datasets/PatronusAI/financebench) — 150 labeled questions with ground-truth answers and evidence page numbers

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Fill in AZURE_OPENAI_* values in .env

# Download PDF subset
python scripts/download_data.py

# Index documents into ChromaDB
python -m scripts.ingest
```

## Run

```bash
python src/main.py
```

## Evaluation

```bash
python -m eval.run
```

---

## ASRs

Key architectural constraints documented in [docs/asr.md](docs/asr.md).

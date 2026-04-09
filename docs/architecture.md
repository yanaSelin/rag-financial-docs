# Architecture — Financial Document Analyst

## System Overview

A RAG system that answers questions over SEC 10-K annual reports. Users query via an interactive CLI with a natural-language question and an access role; the system retrieves authorized chunks from ChromaDB and returns a cited answer. When the answer contains numeric financial data, a matplotlib chart is rendered automatically.

Built with LangChain LCEL + ChromaDB + Azure OpenAI (gpt-4o + text-embedding-3-large).

## Component Diagram

```
scripts/download_data.py
        │
        ▼
   data/pdfs/*.pdf
        │
   ┌────────────────────────────────────────┐
   │          Ingestion Pipeline             │
   │  PyMuPDF: text, image, table extract   │
   │  LLM TOC classification (1 call/doc)   │
   │    → section metadata per chunk        │
   │  Supplementary page-header scan        │
   │    → upgrades broad sections to IS/BS  │
   │  RecursiveCharacterTextSplitter        │
   │    512 tokens, 50-token overlap        │
   │  AzureOpenAI: image → text desc.        │
   │  AzureOpenAI: table → topical prose    │
   │  text-embedding-3-large                │
   └───────────────────┬────────────────────┘
                       ▼
   ChromaDB (local persistent, data/chroma/)
   chunk metadata: {doc_id, company, role,
                    page, content_type,
                    section, version}
                       │
   ┌───────────────────┴────────────────────┐
   │            Query Pipeline               │
   │  user: question + role                  │
   │  role → allowed_companies (where-filter)│
   │                                         │
   │  Single LLM call (gpt-4o):              │
   │    → company token + year               │
   │    → preferred sections list            │
   │    → hypothetical 10-K passage (HyDE)   │
   │                                         │
   │  BM25 leg: question → rank_bm25 index   │
   │    (cached per company set)             │
   │  Semantic leg: HyDE → embedding         │
   │    → ChromaDB with section pre-filter   │
   │  RRF fusion (k=60) → top-5 chunks       │
   │                                         │
   │  LangChain LCEL:                        │
   │    chunks + question → gpt-4o           │
   │    → structured output                  │
   │       {answer, sources[], chart_data?}  │
   └───────────────────┬────────────────────┘
                       ▼
         ChainResult (response + docs)
         → CLI display + optional chart → results/
```

## Key Design Decisions

### D-01: ChromaDB over FAISS and managed vector stores

Three requirements drive this choice:

1. **Incremental updates (ASR-02: Corpus Update Without Rebuild)**: FAISS requires a full index rebuild on any corpus change. ChromaDB supports per-document upsert/delete by `doc_id` — only the changed document is reprocessed.
2. **Access control at retrieval (ASR-03: Access Control at Retrieval)**: ChromaDB's `where`-filter applies metadata predicates at query time before results reach the LLM. FAISS has no native metadata filtering.
3. **Zero infrastructure**: ChromaDB runs as a local persistent store (`data/chroma/`). No external service, no network latency, no credentials beyond the LLM API.

| Option | Why rejected |
|--------|-------------|
| **FAISS** | No metadata filtering; full index rebuild on corpus change — violates ASR-02, ASR-03 |
| **Azure AI Search** | Supports hybrid search and metadata filtering, but requires provisioning an Azure resource. Right choice at production scale; overkill for a single-user analytical tool |
| **Pinecone** | Managed, good metadata filtering, but external service with its own API key and cost |
| **Qdrant** | Local, supports metadata filtering. Rejected only because ChromaDB has first-class LangChain integration. Natural upgrade path if query throughput becomes a bottleneck |

### D-02: Blue-green version swap for zero-downtime corpus updates

A naive delete-then-insert leaves a window where the document has no chunks. A naive insert-then-delete exposes a mixed-version window: both old and new chunks coexist and queries can return an inconsistent blend.

The solution uses `data/versions.json` as an active-version registry:

```
Step 1: insert new chunks (version=NEW)   ← both versions in index; old is still active
Step 2: write NEW to versions.json        ← atomic POSIX rename (tmp → file)
Step 3: retriever reads versions.json → filters where version=NEW
Step 4 (gc): delete stale chunks (version!=NEW)
```

The retriever always scopes queries to `where={"doc_id": X, "version": versions[X]}`, so the mixed-version window (steps 1–2) is never visible to queries. Deletion is deferred to `scripts/ingest.py --gc` — a concurrent reader holding the old version pointer gets slightly stale data but never empty results. At production scale, `--gc` would run as a maintenance job during off-peak hours (ASR-02: Corpus Update Without Rebuild).

### D-03: Metadata pre-filter for access control

Post-retrieval filtering leaks information: chunks are retrieved before access is checked. Pre-filtering via `where={"company": {"$in": allowed}}` enforces access at the vector DB level — no unauthorized content reaches the LLM. Each chunk is indexed with `metadata={"company": ..., "role": ...}`, and the `role` field enables single-key `$eq` filtering when needed (ASR-03: Access Control at Retrieval).

### D-04: Image extraction at ingest, not query time

Extracting and describing images at query time adds 2–5s latency per image. Describing images with the Azure OpenAI deployment during ingestion stores the description as a regular text chunk (`content_type: "image"`) — zero query-time overhead. This keeps end-to-end latency within the interactive budget (ASR-01: Query Response Time, ASR-06: Multi-Modal Content Extraction).

### D-05: Structured output with citations

The LLM is prompted to return `{answer: str, sources: list[{doc_name, page}], chart_data?: dict}` via Pydantic-enforced structured output. Inline citations `(DOC_NAME p.N)` make every claim attributable, enabling faithfulness scoring (DeepEval LLM-judge) and retrieval recall measurement (`evidence_page_num` in returned pages). The optional `chart_data` field carries structured numeric data (labels + values) that the CLI renders as a matplotlib chart saved to `results/` — no separate chart-generation call needed (ASR-04: Answer Faithfulness, ASR-07: Evaluation Traceability).

### D-06: Chunking strategy — 512 tokens, 50-token overlap

Financial 10-K filings mix dense prose, tables, and bullet lists. `RecursiveCharacterTextSplitter` splits on `\n\n` → `\n` → space, preserving paragraph and sentence boundaries before falling back to character splits. 512 tokens holds one financial paragraph with its numbers intact; smaller chunks lose intra-table context, larger chunks dilute retrieval precision. 50-token overlap (~10%) ensures sentences at chunk boundaries are not orphaned. Tuned against ASR-05 (Retrieval Recall ≥ 0.65) via the FinanceBench eval set (ASR-01: Query Response Time).

### D-07: Single structured LLM call — HyDE + company/year filter + section routing

Three query-time signals are needed before retrieval: a hypothetical document passage for semantic search (HyDE), company/year metadata filters, and a preferred-section list for ChromaDB pre-filtering. Separate calls would cost ~1–2s each. A single structured call produces all three simultaneously:

```
question → gpt-4o → {company, year, sections[], hypothetical_passage}
```

The hypothetical passage uses SEC filing language and plausible numbers, so its embedding lands closer to real document chunks than the question embedding alone. The `sections` field feeds the ChromaDB pre-filter on the semantic leg at zero marginal cost (ASR-01: Query Response Time, ASR-05: Retrieval Recall).

### D-08: Hybrid BM25 + semantic search with RRF fusion

Pure semantic search misses exact-match terms (ticker symbols, line items, fiscal year references). Pure BM25 misses semantic paraphrase (analyst vocabulary vs. filing terminology). Combining both with Reciprocal Rank Fusion captures advantages of each:

- **BM25 leg**: rank_bm25 on original question text; index built lazily from `get_all_documents(allowed_companies, company, year)` — scoped to the same company/year filter as the semantic leg; cached per `(allowed_companies, company, year, sections)` key.
- **Semantic leg**: text-embedding-3-large on HyDE passage; ChromaDB cosine similarity with section and company pre-filters applied.
- **RRF (k=60)**: `score = 1/(k + rank_bm25) + 1/(k + rank_semantic)`. k=60 is a well-established value that reduces sensitivity to high-ranked outliers while preserving rank signal from both legs.

**Trade-off**: both legs share the same company/year scope — BM25 cross-company noise (observed when BM25 index covered all documents) is eliminated. The BM25 index cache key includes company and year, so scope changes invalidate the cache automatically (ASR-05: Retrieval Recall, ASR-01: Query Response Time).

### D-09: LLM section routing as ChromaDB pre-filter on the semantic leg

10-K filings have well-defined sections (MD&A, income statement, notes, appendix). Questions about margins route to `income_statement`/`md_a`; questions about derivatives route to `notes`; questions about legal proceedings route to `business`/`notes`. Hard-filtering on section eliminates off-topic chunks from the semantic search candidates.

The section list comes from the same single structured LLM call as HyDE (D-07) — zero additional cost. Section metadata is assigned at ingest via LLM TOC classification (D-11). Fallback: if no sections are predicted or the filtered result set is insufficient, retrieval falls back to unfiltered search (ASR-05: Retrieval Recall).

### D-10: Table summarization — topical prose, raw markdown in metadata

Financial tables (income statements, balance sheets) are dense numbers with minimal prose. Embedding raw tabular text produces weak semantic signal — queries about "operating margin" fail to retrieve a table whose text is a grid of percentages without a natural-language label.

At ingest, each table is summarized by the Azure OpenAI deployment into 4–5 sentences describing **which metrics appear and why they matter** — no specific numbers. This topical prose embeds close to financial questions. The raw table markdown is stored in `metadata.raw_table` and passed to the answer-generation LLM, enabling precise numeric answers from retrieved tables (ASR-05: Retrieval Recall, ASR-06: Multi-Modal Content Extraction).

### D-11: LLM TOC classification for section metadata at ingest

Per-document section metadata must be accurate for section routing (D-09) to work. Rule-based regex on TOC entries misclassified pension schedules, exhibits, and certifications as `md_a` (propagation from the last matched heading), polluting retrieval with appendix content.

Solution: one LLM call per document at ingest time.
1. `_extract_raw_toc(pdf)` extracts `[(name, page)]` from PDF bookmarks or text TOC.
2. `IngestionLLMService.classify_toc(entries)` sends the full entry list to the LLM → `[(name, page, section)]`.
3. `_build_page_map()` propagates section forward with a specificity override (income_statement > notes > appendix at ties).
4. Supplementary page-header scan upgrades pages classified as `other` or broad sections to specific statement types (income_statement, balance_sheet, cash_flow, equity_statement) by scanning the first line of each page.

**Known limitation**: documents with sparse PDF bookmarks (e.g., PepsiCo — 21 top-level entries) may misclassify financial statement pages as `appendix` due to propagation. The retriever fallback (unfiltered search when section filter returns too few results) prevents this from causing recall regressions (ASR-05: Retrieval Recall).

**Cost**: 1 LLM call per document at ingest — 10 calls for the full corpus. Zero query-time overhead.

## Evaluation Design

**Why DeepEval**: token-overlap metrics (F1, BLEU) penalize valid paraphrases and can't assess factual grounding. DeepEval's LLM-judge metrics evaluate answer quality the way a domain expert would. The `AzureJudge` wrapper routes all judgment calls through the same Azure OpenAI endpoint as the rest of the pipeline — no separate eval credentials or model deployment needed. `ContextualPrecision` and `Faithfulness` require the same retrieved context that generated the answer, which is why the pipeline performs retrieval exactly once and passes the same context to both the answer LLM and the eval metrics.

**Metric selection**:

| Metric | Method | Rationale |
|--------|--------|-----------|
| Recall@5 | Evidence page in top-5 retrieved chunk pages (rule-based) | Primary retrieval signal; FinanceBench paper standard; page-exact match is unambiguous and hallucination-proof |
| Faithfulness | DeepEval LLM-judge | Financial domain: incorrect numbers cause material harm. Every answer claim must trace to retrieved context (ASR-04) |
| Answer Relevancy | DeepEval LLM-judge | Validates that section routing and HyDE don't produce off-topic answers |
| Contextual Precision | DeepEval LLM-judge | Are the most relevant chunks ranked at the top? Actionable signal for tuning RRF weights and top_k |

Ground truth: [PatronusAI/financebench](https://huggingface.co/datasets/PatronusAI/financebench) — 19 questions filtered to match 10 indexed documents (5 companies × FY2021/2022). FinanceBench `evidence_page_num` is 0-indexed; chunks use 1-indexed pages — the eval adds `+1` before comparison.

**Results (n=19, temperature=0)**:

| Metric | Target | Actual |
|--------|--------|--------|
| Recall@5 | ≥ 0.65 | **0.632** |
| Faithfulness | ≥ 0.90 | 0.956 |
| Answer Relevancy | ≥ 0.90 | 0.987 |
| Contextual Precision | — | 0.520 |

## Data Flow: Corpus Update

```
Add a document:
  1. scripts/download_data.py saves PDF to data/pdfs/
  2. python scripts/ingest.py --doc PEPSICO_2023_10K
     → LLM TOC classification assigns section to each page
     → supplementary header scan upgrades broad section labels
     → PyMuPDF parses: text chunks, image descriptions, table summaries embedded
     → new chunks upserted into ChromaDB (version=NEW)
     → data/versions.json updated atomically
     → stale chunks remain until: python scripts/ingest.py --gc

Remove a document:
  python scripts/ingest.py --delete PEPSICO_2021_10K
     → ChromaDB delete where doc_id == "PEPSICO_2021_10K"
     → versions.json entry removed
```

## Access Control Model

Role is passed at query time. Enforcement is at ChromaDB retrieval via `where`-filter — no unauthorized chunk reaches the LLM.

| Role | Allowed companies |
|------|-------------------|
| `industrial_analyst` | 3M, CORNING |
| `consumer_analyst` | COCACOLA, PEPSICO |
| `telecom_analyst` | VERIZON |
| `admin` | all |

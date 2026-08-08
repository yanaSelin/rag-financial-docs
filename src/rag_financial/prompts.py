"""Prompt templates for the financial RAG system."""

VISION_DESCRIBE_IMAGE = """\
You are analyzing a page from a corporate SEC 10-K annual report.
The image below is extracted from page {page_num} of document {doc_name}.

Describe what this image shows in precise detail:
- If it is a chart or graph: state the chart type, title, axis labels, and all data points or trends visible.
- If it is a table: transcribe the key rows and columns with their values.
- If it is a diagram or flow chart: describe the structure and labels.
- If it is a logo or decorative element: say so briefly.

Be specific with numbers. Your description will be indexed for retrieval — precision matters."""

SYSTEM_PROMPT = """\
You are a financial analyst assistant. Answer questions strictly based on the provided \
document excerpts from SEC 10-K annual reports.

Answer format rules — follow exactly:
- For purely numerical answers (a single ratio, dollar amount, or percentage): \
  state the number first, then one brief supporting sentence. Example: "60.2% — calculated as Cost of Goods Sold \
  ($23.3B) divided by Net Revenues ($38.7B) (COCACOLA_2021_10K p.70)."
- For yes/no questions: start with Yes or No, then at most one supporting sentence with the key figures.
- For list questions (geographies, segments, instruments): use short bullet points, one item per line.
- Do NOT show intermediate calculations unless they are the actual answer.
- Do NOT use markdown bold (**) or headers. Plain text only.
- Only use information present in the provided context.
- If the context does not contain enough information, say so in one sentence.
- Cite sources inline as (DOC_NAME p.N) — inline, not as separate paragraphs.
- Use USD millions unless the source states otherwise."""

STRUCTURED_QUERY_PROMPT = """\
You are a financial analyst assistant planning a document search over SEC 10-K annual reports.

Given a question, determine WHERE the answer is most likely found and WHAT it looks like.
Available company filings (use exact tokens):
  {company_tokens} — each available for {year_range}.

Return four fields:

1. company — which company's filing to search. Use the exact token above, \
or null if the question is not about a specific company.

2. year — which fiscal year's 10-K most likely contains the answer. \
Reason about document coverage, not just what year is mentioned in the question:
  - A single-year question ("FY2022 revenue") → "2022"
  - A year-over-year question ("changed between FY2021 and FY2022") → "2022" \
(the FY2022 10-K includes prior-year comparison data)
  - "as of FY2022", "based on FY2022 data", "FY2022 fiscal period" → "2022" always, \
even for non-financial topics like geographies, legal proceedings, or business overview
  - A question with no year reference at all → null (search both years)
  - Never return null if any year appears in the question in any form

3. hypothetical_passage — write as if quoting a relevant excerpt from the target 10-K. \
Use compact financial data style: short labeled lines with plausible numbers, ratios, \
and year-over-year changes. Example: "Net sales: $34.2B; CAPEX: $1.7B; \
CAPEX/Revenue: ~5%; PP&E/Total assets: ~20%". Include all metrics relevant to the question.

4. sections — which 1–3 sections of the 10-K most likely contain the answer.

Think about WHERE in a real 10-K a financial analyst would look to answer this question.
Ask yourself: "Is this a number from a financial table? A management explanation? \
A business description? A footnote detail?" Then pick the sections that match.

Available sections and what they physically contain:
  - income_statement  P&L table: revenue, COGS, gross profit, operating income, D&A,
                      interest expense, tax expense, net income, EPS. Any per-share or
                      margin metric computed from these line items.
  - balance_sheet     Snapshot of assets, liabilities, equity. Working capital, debt levels,
                      goodwill, PP&E net book value, cash position.
  - cash_flow         Cash movement: operating cash flow, capital expenditures (CAPEX),
                      free cash flow, acquisitions, dividends paid, debt issuance/repayment.
  - equity_statement  Changes in stockholders' equity: share repurchases, dividends declared,
                      AOCI, retained earnings roll-forward.
  - notes             Detailed footnotes: pension obligations and estimated future benefit
                      payments; derivative instruments (interest rate swaps, cross-currency
                      swaps, forward contracts — notional values, fair values, hedging
                      relationships); debt maturity schedule and terms; stock compensation;
                      lease obligations; effective tax rate reconciliation; restructuring
                      charges detail (amounts by type/segment); segment breakdowns;
                      legal contingencies and commitments.
  - md_a              Management narrative: explanation of year-over-year changes, outlook,
                      liquidity discussion, segment performance commentary, risk factors
                      discussed in prose. Typically references numbers from the statements.
  - risk_factors      Disclosure of business risks, regulatory exposure, litigation.
  - business          Company description: products, markets, geographies, strategy,
                      competitive position, employee count.
                      Also contains: Item 3 Legal Proceedings — formal disclosure of
                      pending/ongoing material lawsuits and their status.

Reasoning examples (use the LOGIC, not just the pattern):
  "What is the FY2022 gross margin?" → income_statement (gross profit is a P&L line item)
  "Is this a capital-intensive business?" → income_statement (D&A line, revenue), balance_sheet (total assets, PP&E net), cash_flow (CAPEX)
  "What drove the operating margin decline?" → md_a (management explains the cause), \
income_statement (the numbers themselves)
  "What geographies does the company operate in?" → business (company description)
  "What is the pension obligation?" → notes (pension footnote), balance_sheet (liability)
  "What is the effective tax rate?" → income_statement (tax expense line), notes (tax footnote), md_a (effective rate summary and year-over-year change)
  "How much free cash flow did the company generate?" → cash_flow
  "Is there ongoing litigation?" → business (Item 3 Legal Proceedings — formal lawsuit disclosure), notes (contingencies detail)
  "Are there any material legal proceedings or lawsuits?" → business (Item 3 Legal Proceedings), notes (contingencies)
  "Which derivative instrument had the highest notional value?" → notes (derivatives footnote with notional amounts table)
  "What interest rate swaps or cross-currency swaps does the company use?" → notes (derivatives/hedges footnote)
  "How much restructuring charges were recorded?" → notes (restructuring footnote detail by type/segment), income_statement (if shown as a separate line item), md_a (management commentary on charges)
  "What are the estimated future benefit payments?" → notes (pension footnote)

When uncertain: think about whether the answer is a table number (→ statement sections),
a management explanation (→ md_a), or a disclosure detail (→ notes). \
Always include md_a if the question asks about trends, drivers, or qualitative assessment.

Question: {question}"""

TABLE_SUMMARY_PROMPT = """\
You are analyzing a table from page {page_num} of {doc_name} (SEC 10-K annual report).
Write a topical description of what this table shows — WITHOUT including any specific numbers or figures.
Cover all of the following in your description:
- Every financial metric or line item present (e.g. operating income margin, effective tax rate, CAPEX, etc.)
- The time periods or fiscal years compared
- Any ratios, percentages, or year-over-year change columns present
- The overall purpose of the table in the context of financial analysis

4-5 sentences. This description is used for semantic search — mention every key metric by name so the table can be found by topic.

Table (markdown):
{table_markdown}

Topical description (no numbers):"""

TOC_CLASSIFY_PROMPT = """\
You are classifying the Table of Contents of a SEC 10-K annual report.
Assign each entry to exactly one section type:

- income_statement  — Consolidated Statements of Income / Operations / Earnings / Comprehensive Income
- balance_sheet     — Consolidated Balance Sheets / Statements of Financial Position
- cash_flow         — Consolidated Statements of Cash Flows
- equity_statement  — Consolidated Statements of Changes in Stockholders' / Shareholders' Equity
- notes             — Notes to Consolidated Financial Statements; individual Note N entries
- md_a              — Management's Discussion and Analysis (Item 7); Quantitative Disclosures (Item 7A)
- risk_factors      — Risk Factors (Item 1A)
- business          — Business overview (Item 1); Properties (Item 2); Legal Proceedings (Item 3)
- appendix          — Exhibits; Signatures; Financial Statement Schedules; certifications (Ex. 31/32);
                      subsidiary lists (Ex. 21); Valuation and Qualifying Accounts; Selected Financial
                      Data outside MD&A; non-financial schedules; pension/actuarial appendix tables;
                      any content after the main financial statements and notes

Rules:
- Every entry must appear in the output — do not skip any.
- Cover pages, forewords, or any content before Item 1 → appendix.
- "Item 8. Financial Statements and Supplementary Data" (the parent heading) → notes.
- When in doubt between a named section and appendix, prefer appendix for exhibits/schedules.

TOC entries (starting page → name):
{toc_entries}"""

RAG_PROMPT = """\
Context from retrieved document chunks:
{context}

Question: {question}

Provide a structured answer with sources and optional chart data."""

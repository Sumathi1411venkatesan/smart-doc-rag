# Smart Document Assistant — Multi-format RAG for Banking & Healthcare

Ask questions in plain words across a folder of mixed company documents — Word, PDF, Excel, PowerPoint, text and images — and get a grounded answer with its exact source. No file names needed.

> "Give me the balance sheet" → finds the right Excel sheet, returns the table, and cites `Horizon_Bank_Financials_FY2025.xlsx — sheet: Balance Sheet`.

## The business problem

Bank and hospital staff lose time searching hundreds of policy documents, reports and spreadsheets. Answers are scattered across formats: a fee in a scanned notice, a figure in an Excel sheet, a rule inside a table in a Word file. A wrong answer is a compliance risk.

## The solution

One assistant that reads every document in the folder, understands the question, finds the right place (even a table cell or a number inside a chart image), and answers only from the documents, with the source shown. Customer data typed into a question is masked before it reaches the AI model.

**Value:** faster service, consistent answers, audit-ready sources, and no customer data sent outside.

## Architecture

```mermaid
flowchart LR
    Q[User question] --> S[Security check<br/>injection block + PII masking]
    S --> I{Intent}
    I -- static: greeting / help --> R1[Fixed reply<br/>no search, no cost]
    I -- dynamic: document question --> H[Hybrid retrieval<br/>vector + BM25, RRF, domain filter]
    H --> P[Child → Parent chunks]
    P --> L[LLM answer<br/>grounded, cited]
    L --> V[Citation check + output PII mask]
    V --> A[Answer + sources]

    subgraph Ingestion
      D[data folder<br/>docx pdf xlsx pptx txt png] --> PR[Parsers per file type<br/>tables → markdown, images → vision]
      PR --> C[Parent-child chunking<br/>+ metadata]
      C --> E[Embeddings<br/>text-embedding-3-small]
      E --> DB[(ChromaDB)]
    end
    DB --> H
```

## How each part works

| Stage | What it does | Why |
|---|---|---|
| **Parsing** (`src/parsers.py`) | Word: text grouped by heading, tables kept whole, embedded images read. PDF: page text + tables. Excel: one table per sheet. PowerPoint: one section per slide. Images: read by a vision model (text, tables, chart values). | Every format becomes clean text with tables in markdown, so rows and columns survive. |
| **Metadata** | Each piece carries `source`, `location` (page / sheet / slide / heading), `kind` (text/table/image), `domain` (banking/healthcare). | Precise citations and filtered search. |
| **Parent-child chunking** (`src/chunker.py`) | Children (~400 chars, 80 overlap) are searched; their parent (whole section/table/slide) is sent to the LLM. Table children repeat the header row. | Sharp search + full context for answering. |
| **Indexing** (`src/indexer.py`) | Children embedded with `text-embedding-3-small`, stored in ChromaDB (cosine). | Meaning-based search. |
| **Security** (`src/guard.py`) | Blocks prompt-injection patterns; masks Aadhaar, PAN, card, phone, email; length limit. | Regulated data must not leak. |
| **Static vs dynamic intent** (`src/guard.py`) | Greetings/help get a fixed reply. Document questions go to RAG, with a domain and a "wants numbers" flag. | Zero cost for small talk; better filtering for real questions. |
| **Hybrid retrieval** (`src/retriever.py`) | Vector search + BM25 keyword search, merged with Reciprocal Rank Fusion; domain filter; table boost for number questions. | Vector catches meaning ("money back" → refund); BM25 catches exact terms (CTR, FIU-IND, ICU). |
| **Grounded answer** (`src/answer.py`) | GPT-4o-mini, temperature 0, answers only from numbered sources, cites `[n]`, says "not found" instead of guessing, does simple calculations with working shown. Citations are verified. | Trustworthy, auditable answers. |
| **Evaluation** (`eval/run_eval.py`) | Golden set of 15 document questions + 3 safety cases. | Every change is measured before it ships. |

## Evaluation results

| Metric | Score |
|---|---|
| Retrieval hit rate | 100% |
| Answer accuracy | 93% |
| Citation rate | 93% |
| Safety checks (static / blocked / not found) | 100% |
| Average latency | 1.3 s per question |

## Sample data

`data/` holds 10 fictional files (Horizon Bank, CarePlus Hospital): annual report (Word with tables and a chart image), credit card terms (PDF), financials (Excel, 4 sheets), retail products (PowerPoint), KYC/AML policy (text), service charges notice (PNG image), health insurance claims policy (PDF), hospital tariff (Excel), admission/discharge policy (Word), health plans (PowerPoint).

## Run it

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
# create .env with:  OPENAI_API_KEY=your-key

python src/chunker.py            # parse all files + parent-child chunks
python src/indexer.py            # embeddings + ChromaDB
python eval/run_eval.py          # quality report
streamlit run app.py             # chat screen at http://localhost:8501
```

New files can be uploaded from the app sidebar; click **Rebuild index**.

## Production next steps

- Azure OpenAI + Azure AI Search for enterprise hosting; Azure Document Intelligence for scanned PDFs
- Role-based access: filter chunks by the user's department in the metadata filter
- Re-ranking model (cross-encoder) after hybrid retrieval
- Incremental indexing (only re-embed changed files) and a scheduled sync from SharePoint
- LLM-as-judge in the evaluation, plus monitoring of cost, latency and "not found" rate

## Tech stack

Python · OpenAI (GPT-4o-mini, text-embedding-3-small, vision) · ChromaDB · BM25 · python-docx · pdfplumber · openpyxl · python-pptx · Streamlit

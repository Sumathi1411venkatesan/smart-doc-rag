# Smart Document Assistant → Bank & Hospital AI Agents

An end-to-end GenAI project for **banking and healthcare**, built in two layers:

1. **Multi-format RAG** — ask questions in plain English across Word, PDF, Excel, PowerPoint, text and images, and get grounded answers with exact sources.
2. **Multi-agent system** — a router, banking and hospital agents (documents + live APIs), and a reviewer agent; actions that change data wait for **human approval**; voice in and out; deployed as a monitored web service.

> "Give me the balance sheet" → finds the right Excel sheet and cites it.
> "Book Dr. Anand on 14 December at 11:30 for Ravi Kumar" → finds the slot, **asks for approval**, then books it and writes an audit trail.

All data and APIs are fictional (Horizon Bank, CarePlus Hospital).

## The business problem

Bank and hospital staff lose time searching scattered documents and switching between systems. Answers hide in a spreadsheet cell, a table inside a Word report or a scanned notice. Wrong answers are a compliance risk, and automated actions on customer data need control.

## The solution

One assistant that reads every document, talks to live systems, checks its own work, and never changes data without a human approving it. Customer data is masked before it reaches the AI model, and every action is audited.

## Architecture

```mermaid
flowchart LR
    U[User: text or voice] --> STT[Speech-to-text]
    STT --> S
    U --> S[Security check<br/>injection block, PII mask]
    S --> I{Intent}
    I -- static --> R0[Fixed reply]
    I -- dynamic --> RT[Router agent<br/>+ keyword guardrail<br/>splits mixed questions]
    RT --> BA[Banking agent]
    RT --> HA[Hospital agent]
    BA --> T1[Tools: hybrid RAG search,<br/>calculator, dates,<br/>bank API]
    HA --> T2[Tools: hybrid RAG search,<br/>calculator, dates,<br/>hospital API]
    T2 -. write actions .-> AP[Human approval queue<br/>+ audit log]
    BA --> RV[Reviewer agent<br/>checks numbers, periods, sources]
    HA --> RV
    RV -- problems --> BA
    RV -- problems --> HA
    RV -- approved --> A[Answer + sources<br/>+ text-to-speech]
```

## Layer 1 — Multi-format RAG

| Part | What it does | Why |
|---|---|---|
| Parsers (`src/parsers.py`) | Word (text by heading, tables, images in place), PDF (pages + tables), Excel (sheet tables), PowerPoint (slides), images (vision model) | Every format becomes clean text; tables stay tables; charts become numbers |
| Parent-child chunking (`src/chunker.py`) | Search on ~400-char children, answer with the full parent; tables repeat headers | Sharp search, complete context |
| Index (`src/indexer.py`) | `text-embedding-3-small` + ChromaDB | Search by meaning |
| Security + intent (`src/guard.py`) | Injection blocking, PII masking, static vs dynamic intent, domain detection | Safe and cheap |
| Hybrid retrieval (`src/retriever.py`) | Vector + BM25 merged with Reciprocal Rank Fusion, domain filter, table/image boost | Meaning and exact terms |
| Grounded answer (`src/answer.py`) | Answers only from sources, cites `[n]`, says "not found" | No hallucination |
| RAG eval (`eval/run_eval.py`) | 15 questions + 3 safety cases | **100% retrieval, 93% accuracy, 1.3 s** |

## Layer 2 — Agents

| Part | What it does |
|---|---|
| Tool agent (`agents/tool_agent.py`) | Function calling: search, safe calculator, today, days between dates (LLMs never do maths or dates themselves) |
| Multi-agent (`agents/multi_agent.py`) | Router (fail-open, keyword guardrail, query decomposition) → specialist agents → reviewer with one retry; loop guard on repeated tool calls |
| API tools (`agents/api_tools.py`, `apis/mock_services.py`) | FastAPI mock bank + hospital APIs; API key, timeouts, retry with backoff on GET only, clear error messages |
| Human approval (`agents/approvals.py`) | Write actions are queued, never run by the agent; approve/reject from CLI or web; durable queue; audit log `requested → approved → executed` |
| Voice + chat UI (`agent_app.py`) | Streamlit: mic input (Whisper with vocabulary hint), spoken answers, agent trace, approval buttons |
| Service (`service.py`) | FastAPI: `/ask`, `/approvals`, `/metrics`, `/health`; bearer token; per-request latency, tokens and cost logged (PII masked) |
| Agent eval (`eval/agent_eval.py`) | 9 end-to-end cases checking answers **and** agent traces (routing, tool use, approval, blocking) |
| Deploy | `Dockerfile` + `docker-compose.yml` (mock API + agent service), non-root, key from `.env` |

## Real bugs found and fixed (from testing)

1. The LLM counted days between dates itself and was wrong → `days_between` tool.
2. Chart values lost to balance-sheet tables → images kept inside their section + image boost.
3. Agent wrote year-end figures as quarterly ones → reviewer agent checks periods and numbers.
4. Agent invented a source file for a mixed question → router splits questions per domain.
5. Router refused "2025" questions as "future" → today's date in the prompt + keyword guardrail + fail-open routing.
6. Agent repeated the same search 10 times → loop guard + forced final answer.
7. Approval queue lost on page reload → file-backed queue; approved actions run only from an allow-list.

## Run it

```bash
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
# .env:  OPENAI_API_KEY=your-key

python src/chunker.py && python src/indexer.py     # build the index
python eval/run_eval.py                            # RAG quality

uvicorn apis.mock_services:app --port 8000         # terminal 1: mock bank + hospital APIs
python agents/multi_agent.py --api                 # terminal 2: agents in the terminal
streamlit run agent_app.py                         # or: voice + chat screen
uvicorn service:app --port 9000                    # or: web service (/docs, token agent-token-123)
python eval/agent_eval.py                          # agent tests

docker compose up --build                          # everything in containers
```

## Production next steps

Azure OpenAI + Azure AI Search; role-based document access through metadata filters; conversation memory; approvals in a database with user identity (SSO); smaller model for routing and caching to cut the ~7.5 s multi-agent latency; tracing with OpenTelemetry; deployment on AKS or OpenShift with probes on `/health`.

## Tech stack

Python · OpenAI (GPT-4o-mini, embeddings, Whisper, TTS, vision) · ChromaDB · BM25 · FastAPI · Streamlit · Docker

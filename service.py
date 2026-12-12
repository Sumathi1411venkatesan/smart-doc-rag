"""
Practice Step 7 + 8 - The agents as a production web service, with monitoring.

Endpoints (all need the header  Authorization: Bearer <AGENT_SERVICE_TOKEN>  except /health).
In the /docs page click the "Authorize" button and paste the token (agent-token-123).
  POST /ask                      {"question": "..."} -> answer, agent trace, latency, tokens, cost
  GET  /approvals                actions waiting for a human
  POST /approvals/{request_id}   {"approve": true, "approver": "name"}
  GET  /metrics                  requests, errors, latency (avg / p95), tokens, cost, routes
  GET  /health                   for load balancers and Kubernetes / OpenShift probes

Every request is logged as one JSON line in logs/requests.jsonl:
request id, time, route, latency, tokens, estimated cost, status. Questions are logged
only after PII masking, so no card or Aadhaar numbers end up in logs.

Run locally (mock API must be running on port 8000):
    uvicorn service:app --port 9000
Then open http://localhost:9000/docs
"""
import contextlib
import io
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "agents"))
load_dotenv()
import approvals                     # noqa: E402
import multi_agent                   # noqa: E402
from guard import mask_pii           # noqa: E402

TOKEN = os.getenv("AGENT_SERVICE_TOKEN", "agent-token-123")
REQUEST_LOG = os.path.join("logs", "requests.jsonl")
# gpt-4o-mini price per 1M tokens in USD (check the current price list; used only for estimates)
PRICE_IN, PRICE_OUT = 0.15, 0.60

app = FastAPI(title="Bank & Hospital Agent Service", version="1.0")
bearer = HTTPBearer(auto_error=False)   # standard bearer-token security: adds the Authorize button


class AskRequest(BaseModel):
    question: str


class Decision(BaseModel):
    approve: bool
    approver: str


def check_token(creds):
    if creds is None or creds.credentials != TOKEN:
        raise HTTPException(status_code=401, detail="Missing or invalid bearer token")


def log_request(row):
    os.makedirs("logs", exist_ok=True)
    with open(REQUEST_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.now().isoformat(timespec="seconds")}


@app.post("/ask")
def ask(req: AskRequest, creds: HTTPAuthorizationCredentials = Depends(bearer)):
    check_token(creds)
    rid = uuid.uuid4().hex[:8]
    start = time.perf_counter()
    multi_agent.reset_usage()
    trace_buf = io.StringIO()
    status, answer = "ok", ""
    try:
        with contextlib.redirect_stdout(trace_buf):
            answer = multi_agent.answer_question(req.question)
    except Exception as e:                       # never leak a stack trace to the caller
        status, answer = "error", f"Sorry, something went wrong (request {rid})."
        trace_buf.write(f"\nERROR: {type(e).__name__}: {e}")
    latency_ms = round((time.perf_counter() - start) * 1000)
    trace = trace_buf.getvalue().strip()
    u = dict(multi_agent.USAGE)
    cost = (u["prompt_tokens"] * PRICE_IN + u["completion_tokens"] * PRICE_OUT) / 1_000_000
    route = (re.search(r"\[router\] -> (\w+)", trace) or re.search(r"\[(security|intent)\]", trace))
    row = {"request_id": rid, "time": datetime.now().isoformat(timespec="seconds"),
           "question": mask_pii(req.question)[0][:200], "route": route.group(1) if route else "unknown",
           "status": status, "latency_ms": latency_ms, "llm_calls": u["calls"],
           "prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
           "est_cost_usd": round(cost, 6), "pending_approvals": len(approvals.pending())}
    log_request(row)
    return {**row, "answer": answer, "trace": trace}


@app.get("/approvals")
def list_approvals(creds: HTTPAuthorizationCredentials = Depends(bearer)):
    check_token(creds)
    return approvals.pending()


@app.post("/approvals/{request_id}")
def decide(request_id: str, d: Decision, creds: HTTPAuthorizationCredentials = Depends(bearer)):
    check_token(creds)
    if request_id not in approvals.pending():
        raise HTTPException(status_code=404, detail=f"{request_id} not found or already decided")
    return {"result": approvals.decide(request_id, d.approve, d.approver)}


@app.get("/metrics")
def metrics(creds: HTTPAuthorizationCredentials = Depends(bearer)):
    check_token(creds)
    try:
        rows = [json.loads(line) for line in open(REQUEST_LOG, encoding="utf-8")]
    except FileNotFoundError:
        rows = []
    if not rows:
        return {"requests": 0}
    lat = sorted(r["latency_ms"] for r in rows)
    routes = {}
    for r in rows:
        routes[r["route"]] = routes.get(r["route"], 0) + 1
    return {
        "requests": len(rows),
        "errors": sum(r["status"] != "ok" for r in rows),
        "latency_ms_avg": round(sum(lat) / len(lat)),
        "latency_ms_p95": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
        "tokens_total": sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows),
        "est_cost_usd_total": round(sum(r["est_cost_usd"] for r in rows), 4),
        "est_cost_usd_per_request": round(sum(r["est_cost_usd"] for r in rows) / len(rows), 6),
        "routes": routes,
        "approvals_waiting": len(approvals.pending()),
    }

"""
Practice Step 5 - Human-in-the-loop approval + audit log.

Rule: agents may READ on their own (balances, documents, free slots),
but any action that CHANGES something (booking, blocking a card, a refund) is never
executed by the agent. The agent can only REQUEST it. A human approves or rejects,
and only then is the real API called.

The approval queue is saved in a file (logs/pending_approvals.json), not in memory,
so it survives screen reloads, restarts, and works from the command line and the web
screen at the same time. Approved actions run from a fixed list of allowed tools
(EXECUTORS), never from anything the LLM wrote.

Every step is written to logs/audit_log.jsonl (one JSON line per event):
requested -> approved/rejected -> executed (with the API result).
"""
import json
import os
from datetime import datetime

LOG_DIR = "logs"
AUDIT_FILE = os.path.join(LOG_DIR, "audit_log.jsonl")
PENDING_FILE = os.path.join(LOG_DIR, "pending_approvals.json")


def _executors():
    from api_tools import book_appointment
    return {"book_appointment": book_appointment}   # add block_card, refund, ... here


WRITE_TOOLS = {"book_appointment"}


def audit(event, request_id, **data):
    os.makedirs(LOG_DIR, exist_ok=True)
    row = {"time": datetime.now().isoformat(timespec="seconds"), "event": event, "request_id": request_id, **data}
    with open(AUDIT_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _load():
    try:
        with open(PENDING_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"next": 1, "items": {}}


def _save(data):
    os.makedirs(LOG_DIR, exist_ok=True)
    tmp = PENDING_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, PENDING_FILE)     # write-then-rename: the file is never half written


def describe(tool, args):
    return f"{tool}(" + ", ".join(f"{k}={v!r}" for k, v in args.items()) + ")"


def request_approval(tool, args, fn=None, agent="agent"):
    """Called instead of running a write tool. Queues the action and returns a message for the LLM."""
    data = _load()
    rid = f"AP{data['next']:04d}"
    data["next"] += 1
    data["items"][rid] = {"tool": tool, "args": args, "agent": agent,
                          "requested_at": datetime.now().isoformat(timespec="seconds")}
    _save(data)
    audit("requested", rid, tool=tool, args=args, agent=agent)
    return (f"NOT DONE YET. This action changes data, so it was sent for human approval as request {rid}: "
            f"{describe(tool, args)}. Tell the user the details and that it will happen only after they approve.")


def pending():
    return _load()["items"]


def decide(rid, approved, approver):
    """A human approves or rejects. Only an approval runs the real API call."""
    data = _load()
    p = data["items"].pop(rid, None)
    if p is None:
        return f"Request {rid} not found or already decided."
    _save(data)
    if not approved:
        audit("rejected", rid, approver=approver)
        return f"Request {rid} rejected by {approver}. Nothing was changed."
    audit("approved", rid, approver=approver)
    fn = _executors().get(p["tool"])
    try:
        result = fn(**p["args"]) if fn else f"tool {p['tool']} is not allowed"
    except Exception as e:
        result = f"tool error: {e}"
    audit("executed", rid, result=result[:500])
    return f"Request {rid} approved by {approver} and executed. Result: {result}"

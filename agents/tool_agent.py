"""
Practice Step 2 - A single AI agent with tools (OpenAI function calling).

RAG answers one question from documents. An AGENT can plan: it decides which tool
to use, calls it, reads the result, and decides the next step, until it can answer.

Tools this agent has:
  1. search_documents(query) -> our hybrid RAG search from Step 1 (with sources)
  2. calculator(expression)  -> exact maths, so the LLM never guesses numbers
  3. get_today()             -> today's date (LLMs don't know the date)
  4. days_between(start, end) -> exact number of days between two dates

The loop:
  user question -> security check -> LLM decides -> call tool(s) -> give results back
  -> LLM decides again ... -> final answer (max 6 rounds, so it can never loop forever)

Run from the project folder:   python agents\tool_agent.py
"""
import ast
import json
import operator
import os
import sys
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from guard import detect_intent, mask_pii, security_check
from indexer import openai_client
from retriever import retrieve

MODEL = "gpt-4o-mini"
MAX_ROUNDS = 6

SYSTEM_PROMPT = """You are an assistant for a bank (Horizon Bank) and a hospital (CarePlus).
You have tools. Use them; do not answer facts from memory.
- For any fact about rates, fees, policies, charges, reports or rules: call search_documents.
  Break a question into several searches if it has several parts.
- For any arithmetic (totals, discounts, differences, days): call calculator. Never do maths in your head.
- For anything about today's date: call get_today. For the number of days between two dates:
  call days_between (never count days of months yourself).
- For growth or percentage: first find BOTH numbers with search_documents, then call calculator
  with those exact numbers, for example (new - old) / old * 100.
- In the final answer, cite every fact as (file | location) from the search results.
- If the documents do not have the answer, say so clearly.
Keep the final answer short and clear."""

# ---------------- tools ----------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod}


def calculator(expression: str) -> str:
    """Safe calculator: only numbers and + - * / ** % ( ). No eval(), so no code can run."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only numbers and + - * / ** % ( ) are allowed")
    try:
        result = ev(ast.parse(expression.replace(",", ""), mode="eval").body)
        return str(round(result, 4))
    except Exception as e:
        return f"calculator error: {e}"


def search_documents(query: str) -> str:
    """Hybrid RAG search from Step 1. Returns the top sections with their sources."""
    intent = detect_intent(query)
    domain = intent.get("domain", "any")
    results = retrieve(query, domain, intent.get("wants_numbers", False), top_parents=4)
    if not results:
        return "No matching documents found."
    return "\n\n".join(f"SOURCE: {r['source']} | {r['location']}\n{r['text'][:1500]}" for r in results)


def get_today() -> str:
    return date.today().isoformat()


def days_between(start_date: str, end_date: str) -> str:
    """Exact days between two dates in YYYY-MM-DD format (end minus start)."""
    try:
        return str((date.fromisoformat(end_date) - date.fromisoformat(start_date)).days)
    except ValueError as e:
        return f"date error: {e}. Use YYYY-MM-DD."


TOOLS = {"search_documents": search_documents, "calculator": calculator, "get_today": get_today,
         "days_between": days_between}

# Tool descriptions the LLM reads to decide which tool to call (JSON schema)
TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "search_documents",
        "description": "Search the bank and hospital documents (policies, rates, fees, tariffs, reports). "
                       "Returns matching sections with file name and location.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for, in plain words"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Exact arithmetic. Example: '12000 * 5' or '(48900 - 41200) / 41200 * 100'.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "get_today", "description": "Returns today's date as YYYY-MM-DD.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "days_between",
        "description": "Exact number of days between two dates. Dates must be YYYY-MM-DD.",
        "parameters": {"type": "object", "properties": {
            "start_date": {"type": "string"}, "end_date": {"type": "string"}},
            "required": ["start_date", "end_date"]}}},
]


# ---------------- agent loop ----------------
def run_agent(question: str, verbose=True):
    ok, clean_q, pii = security_check(question)
    if not ok:
        return clean_q
    if pii and verbose:
        print(f"   [security] masked {pii}")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": clean_q}]
    for round_no in range(1, MAX_ROUNDS + 1):
        resp = openai_client().chat.completions.create(model=MODEL, temperature=0,
                                                       messages=messages, tools=TOOL_SPECS)
        msg = resp.choices[0].message
        if not msg.tool_calls:                      # no more tools needed -> final answer
            answer, _ = mask_pii(msg.content or "")
            return answer

        messages.append({"role": "assistant", "content": msg.content,
                         "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            if verbose:
                print(f"   [round {round_no}] tool: {name}({', '.join(f'{k}={v!r}' for k, v in args.items())})")
            try:
                result = TOOLS[name](**args)
            except Exception as e:                  # a broken tool must not crash the agent
                result = f"tool error: {e}"
            if verbose and name != "search_documents":
                print(f"              -> {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
    return "Stopped: too many steps. Please ask a simpler question."


if __name__ == "__main__":
    for q in [
        "What is the ICU charge per day at the hospital, and what is the total for 5 days?",
        "A Gold plan patient stays 4 days in a private single room. Room rent is limited by the plan. "
        "How much of the daily room charge is above the limit, and what is the extra for 4 days?",
        "What were total deposits in Q1 and Q4 2025, and what is the growth in percent?",
        "How many days from today until 31 March 2027?",
        "A senior citizen needs 2 cheque books and a duplicate passbook. What is the total charge?",
    ]:
        print(f"\nQ: {q}")
        print(f"A: {run_agent(q)}")
        print("-" * 70)

    print("\nAsk your own questions (type 'exit' to stop).")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        print(f"A: {run_agent(q)}")

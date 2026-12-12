"""
Practice Step 4 - API tools the agents can call.

Production rules for calling an external API from an agent:
  - timeout on every call (an agent must never hang)
  - retry with backoff ONLY on temporary errors (503, timeouts, connection errors),
    and only for safe calls (GET). A booking (POST) is never retried automatically,
    or the patient could be booked twice.
  - turn every error into a short message the LLM can understand and act on
  - the API key comes from .env, never from the prompt
"""
import json
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("SERVICE_URL", "http://localhost:8000")
API_KEY = os.getenv("SERVICE_API_KEY", "demo-key-123")
TIMEOUT = 5
RETRIES = 3


def call_api(method, path, params=None, body=None):
    attempts = RETRIES if method == "GET" else 1
    for attempt in range(1, attempts + 1):
        try:
            r = requests.request(method, f"{BASE_URL}{path}", params=params, json=body,
                                 headers={"X-API-Key": API_KEY}, timeout=TIMEOUT)
            if r.status_code == 503 and attempt < attempts:
                print(f"      [api] {path} busy (503), retry {attempt}/{attempts - 1}")
                time.sleep(0.5 * 2 ** (attempt - 1))   # 0.5s, 1s ...
                continue
            if r.ok:
                return json.dumps(r.json())
            detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith(
                "application/json") else r.text
            return f"API error {r.status_code}: {detail}"
        except (requests.ConnectionError, requests.Timeout) as e:
            if attempt < attempts:
                print(f"      [api] {path} not reachable, retry {attempt}/{attempts - 1}")
                time.sleep(0.5 * 2 ** (attempt - 1))
                continue
            return f"API unavailable ({type(e).__name__}). Is the mock API running on {BASE_URL}?"
    return "API error: still busy after retries. Tell the user to try again later."


# ---------------- tools ----------------
def get_account_balance(account_id: str) -> str:
    return call_api("GET", f"/bank/accounts/{account_id}")


def get_recent_transactions(account_id: str, limit: int = 5) -> str:
    return call_api("GET", f"/bank/accounts/{account_id}/transactions", params={"limit": limit})


def find_doctors(specialty: str = "") -> str:
    return call_api("GET", "/hospital/doctors", params={"specialty": specialty})


def book_appointment(doctor_id: str, slot: str, patient_name: str) -> str:
    return call_api("POST", "/hospital/appointments",
                    body={"doctor_id": doctor_id, "slot": slot, "patient_name": patient_name})


BANK_API_TOOLS = {"get_account_balance": get_account_balance, "get_recent_transactions": get_recent_transactions}
HOSPITAL_API_TOOLS = {"find_doctors": find_doctors, "book_appointment": book_appointment}


def spec(name, description, props, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": required}}}


BANK_API_SPECS = [
    spec("get_account_balance", "Live balance of a customer's bank account from the core banking API.",
         {"account_id": {"type": "string", "description": "Account number, e.g. 1001"}}, ["account_id"]),
    spec("get_recent_transactions", "Latest transactions of a bank account from the core banking API.",
         {"account_id": {"type": "string"}, "limit": {"type": "integer", "description": "1 to 20"}},
         ["account_id"]),
]
HOSPITAL_API_SPECS = [
    spec("find_doctors", "Doctors and their free appointment slots from the hospital scheduling API. "
                         "Specialty examples: cardiology, orthopedics, general medicine.",
         {"specialty": {"type": "string"}}, []),
    spec("book_appointment", "Book an appointment. Use a doctor_id and an exact free slot from find_doctors.",
         {"doctor_id": {"type": "string"}, "slot": {"type": "string", "description": "e.g. 2026-12-14 10:00"},
          "patient_name": {"type": "string"}}, ["doctor_id", "slot", "patient_name"]),
]

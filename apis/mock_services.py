"""
Practice Step 4 - Mock bank and hospital APIs (FastAPI).

Real projects connect agents to live systems: core banking, hospital booking, CRM.
These mock APIs behave like real ones, so the agents can practise on them:
  - API key in a header (X-API-Key), 401 if missing or wrong
  - proper HTTP errors: 404 not found, 409 slot already taken, 422 bad input
  - one endpoint is "flaky" (fails 1 in 4 calls with 503), to test retries

Start it in its own terminal, from the project folder:
    uvicorn apis.mock_services:app --port 8000
Then open http://localhost:8000/docs to see and try every endpoint.
"""
import os
import random
from datetime import date, timedelta

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

API_KEY = os.getenv("SERVICE_API_KEY", "demo-key-123")
FLAKY_RATE = 0.25

app = FastAPI(title="Horizon Bank + CarePlus Hospital mock APIs")

# ---------------- fake data (in memory) ----------------
ACCOUNTS = {
    "1001": {"holder": "Ravi Kumar", "type": "Savings", "balance": 84250.75, "currency": "INR"},
    "1002": {"holder": "Meena S", "type": "Salary", "balance": 15890.00, "currency": "INR"},
}
TRANSACTIONS = {
    "1001": [("2026-12-10", "UPI - Grocery store", -1850.00), ("2026-12-08", "Salary credit", 65000.00),
             ("2026-12-05", "Electricity bill", -2310.50), ("2026-12-03", "ATM withdrawal", -5000.00),
             ("2026-12-01", "Card - Fuel", -3200.00)],
    "1002": [("2026-12-09", "UPI - Pharmacy", -640.00), ("2026-12-01", "Salary credit", 42000.00)],
}
DOCTORS = [
    {"id": "D01", "name": "Dr. Anand", "specialty": "cardiology"},
    {"id": "D02", "name": "Dr. Priya", "specialty": "orthopedics"},
    {"id": "D03", "name": "Dr. Kumar", "specialty": "general medicine"},
]
BOOKED = {}   # (doctor_id, slot) -> booking


def all_slots():
    """Next 3 days, 3 slots a day, starting tomorrow."""
    days = [date.today() + timedelta(days=i) for i in range(1, 4)]
    return [f"{d.isoformat()} {t}" for d in days for t in ("10:00", "11:30", "16:00")]


# ---------------- business logic (plain functions, easy to test) ----------------
def check_key(key):
    if key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def get_account(account_id):
    acc = ACCOUNTS.get(account_id)
    if not acc:
        raise HTTPException(status_code=404, detail=f"Account {account_id} not found")
    return {"account": f"XXXX{account_id[-2:]}", **acc}


def get_transactions(account_id, limit):
    if account_id not in ACCOUNTS:
        raise HTTPException(status_code=404, detail=f"Account {account_id} not found")
    if not 1 <= limit <= 20:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 20")
    return [{"date": d, "description": t, "amount": a} for d, t, a in TRANSACTIONS[account_id][:limit]]


def find_doctors(specialty):
    if random.random() < FLAKY_RATE:   # simulate a busy upstream system
        raise HTTPException(status_code=503, detail="Scheduling service busy, try again")
    docs = [d for d in DOCTORS if specialty.lower() in d["specialty"]] if specialty else DOCTORS
    return [{**d, "free_slots": [s for s in all_slots() if (d["id"], s) not in BOOKED]} for d in docs]


def book(doctor_id, slot, patient_name):
    if doctor_id not in {d["id"] for d in DOCTORS}:
        raise HTTPException(status_code=404, detail=f"Doctor {doctor_id} not found")
    if slot not in all_slots():
        raise HTTPException(status_code=422, detail=f"Slot must be one of the free slots, like '{all_slots()[0]}'")
    if (doctor_id, slot) in BOOKED:
        raise HTTPException(status_code=409, detail="This slot is already booked. Pick another free slot.")
    booking = {"booking_id": f"BK{len(BOOKED) + 1:04d}", "doctor_id": doctor_id, "slot": slot,
               "patient_name": patient_name, "status": "confirmed"}
    BOOKED[(doctor_id, slot)] = booking
    return booking


# ---------------- HTTP endpoints ----------------
class BookingRequest(BaseModel):
    doctor_id: str
    slot: str
    patient_name: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/bank/accounts/{account_id}")
def api_account(account_id: str, x_api_key: str = Header(default="")):
    check_key(x_api_key)
    return get_account(account_id)


@app.get("/bank/accounts/{account_id}/transactions")
def api_transactions(account_id: str, limit: int = 5, x_api_key: str = Header(default="")):
    check_key(x_api_key)
    return get_transactions(account_id, limit)


@app.get("/hospital/doctors")
def api_doctors(specialty: str = "", x_api_key: str = Header(default="")):
    check_key(x_api_key)
    return find_doctors(specialty)


@app.post("/hospital/appointments")
def api_book(req: BookingRequest, x_api_key: str = Header(default="")):
    check_key(x_api_key)
    return book(req.doctor_id, req.slot, req.patient_name)

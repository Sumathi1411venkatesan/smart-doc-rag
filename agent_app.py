"""
Practice Step 6 - Voice + chat screen for the multi-agent assistant (Streamlit).

- Type a question, or press the mic and SPEAK it.
  Speech -> text with OpenAI speech-to-text (Whisper), then the normal agent pipeline.
- The answer is shown and also READ ALOUD (OpenAI text-to-speech).
- Every answer has an "Agent trace" box: router, agents, tool calls, reviewer.
- Actions that change data (bookings) wait in the sidebar with Approve / Reject buttons.

Run from the project folder (keep the mock API running in another terminal):
    streamlit run agent_app.py
"""
import contextlib
import io
import os
import re
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "agents"))
import approvals                       # noqa: E402
from indexer import openai_client      # noqa: E402
from multi_agent import answer_question  # noqa: E402

STT_MODEL = "whisper-1"
TTS_MODEL = "tts-1"
TTS_VOICE = "alloy"

st.set_page_config(page_title="Bank & Hospital AI Assistant", page_icon="🤖", layout="wide")


# ---------------- voice helpers ----------------
# Words the speech model should expect. This "vocabulary hint" fixes most mis-hearings
# of names and domain terms (without it, "CarePlus" or "cardiology" can come out as nonsense).
STT_HINT = ("Horizon Bank, CarePlus Hospital, account balance, transactions, cardiology, orthopedics, "
            "appointment, ICU charge, room rent, Gold plan, Silver plan, deposits, Ravi Kumar, Meena")


def speech_to_text(audio_bytes):
    result = openai_client().audio.transcriptions.create(
        model=STT_MODEL, file=("question.wav", audio_bytes), language="en", prompt=STT_HINT)
    return result.text.strip()


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def say_datetime(m):
    """'2026-12-13 16:00' -> '13 December, 4 PM' (how a person would say it)."""
    y, mo, d, hh, mm = (int(x) if x else 0 for x in m.groups())
    out = f"{d} {MONTHS[mo - 1]}"
    if m.group(4):
        h12 = hh % 12 or 12
        out += f", {h12}{':' + f'{mm:02d}' if mm else ''} {'AM' if hh < 12 else 'PM'}"
    return out


def text_for_speech(answer):
    """Speak only the answer part: drop the EVIDENCE list, markdown and long tails."""
    text = answer.split("EVIDENCE:")[0].replace("ANSWER:", "")
    text = re.sub(r"(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{1,2}):(\d{2}))?", say_datetime, text)
    text = re.sub(r"[*#`|_>]", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)     # [Horizon Bank] labels
    return " ".join(text.split())[:600]


def text_to_speech(text):
    resp = openai_client().audio.speech.create(model=TTS_MODEL, voice=TTS_VOICE, input=text)
    return resp.content


def run_agents(question):
    """Run the full pipeline and capture the agent trace that it prints."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        answer = answer_question(question)
    return answer, buf.getvalue().strip()


# ---------------- sidebar: approvals ----------------
with st.sidebar:
    st.header("✅ Approvals")
    pending = approvals.pending()
    if not pending:
        st.caption("Nothing waiting. Bookings and other changes appear here before they run.")
    for rid, p in pending.items():
        with st.container(border=True):
            st.markdown(f"**{rid}** · asked by {p['agent']}")
            st.code(approvals.describe(p["tool"], p["args"]), language=None)
            c1, c2 = st.columns(2)
            if c1.button("Approve", key=f"ok-{rid}", type="primary"):
                st.session_state.last_decision = approvals.decide(rid, True, approver="Sumathi (web)")
                st.rerun()
            if c2.button("Reject", key=f"no-{rid}"):
                st.session_state.last_decision = approvals.decide(rid, False, approver="Sumathi (web)")
                st.rerun()
    if st.session_state.get("last_decision"):
        st.info(st.session_state.last_decision)

    st.divider()
    speak = st.toggle("🔊 Read answers aloud", value=True)
    st.caption("Try: balance of account 1001 · book a cardiology appointment for Ravi Kumar · "
               "ICU charge per day · deposit growth Q1 to Q4 2025")

# ---------------- chat ----------------
st.title("🤖 Bank & Hospital AI Assistant")
st.caption("Multi-agent: router → banking / hospital agents (documents + live APIs) → reviewer · "
           "changes need your approval")

if "chat" not in st.session_state:
    st.session_state.chat = []
    st.session_state.last_audio_id = None

for i, turn in enumerate(st.session_state.chat):
    with st.chat_message("user"):
        st.markdown(("🎤 " if turn["voice"] else "") + turn["q"])
    with st.chat_message("assistant"):
        st.markdown(turn["a"])
        if turn["trace"]:
            with st.expander("Agent trace"):
                st.code(turn["trace"], language=None)
        if turn.get("audio"):   # only the newest answer plays by itself
            st.audio(turn["audio"], format="audio/mp3", autoplay=(i == len(st.session_state.chat) - 1))

question, from_voice = None, False
audio = st.audio_input("🎤 Speak your question")
if audio is not None:
    audio_id = hash(audio.getvalue())
    if audio_id != st.session_state.last_audio_id:     # handle each recording only once
        st.session_state.last_audio_id = audio_id
        with st.spinner("Listening..."):
            heard = speech_to_text(audio.getvalue())
        if len(heard.split()) < 3:     # too short to be a real question: ask again, don't guess
            st.warning(f"I heard only: \"{heard}\". Please hold the mic a little longer and say the full question.")
        else:
            question, from_voice = heard, True

typed = st.chat_input("...or type your question")
if typed:
    question, from_voice = typed, False

if question:
    with st.chat_message("user"):
        st.markdown(("🎤 " if from_voice else "") + question)
    with st.chat_message("assistant"):
        with st.spinner("Agents are working..."):
            answer, trace = run_agents(question)
            voice = None
            if speak:
                try:
                    voice = text_to_speech(text_for_speech(answer))
                except Exception as e:
                    trace += f"\n(voice output failed: {e})"
    st.session_state.chat.append({"q": question, "a": answer, "trace": trace, "voice": from_voice, "audio": voice})
    st.rerun()   # redraw: shows the answer, plays the voice, and any new approval in the sidebar

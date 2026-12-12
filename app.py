"""
Step 9 - Chat screen (Streamlit).

Run from the project folder:   streamlit run app.py

- Ask questions in plain words, no file names needed.
- Every answer shows its sources, the route (static / dynamic / blocked) and any masked personal data.
- "Show retrieved context" lets you see exactly what text the LLM was given (useful in a demo).
- Sidebar: see the files in the data folder, upload new files, and rebuild the index.
"""
import importlib
import json
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

DATA = Path("data")
st.set_page_config(page_title="Smart Document Assistant", page_icon="📄", layout="wide")


def rebuild_index():
    """Parse every file again -> chunk -> embed -> store. Then reload the search modules."""
    import chunker
    import indexer
    for f in ("parsed_sections.json",):
        if os.path.exists(f):
            os.remove(f)
    sections = chunker.load_sections(str(DATA))
    parents, children = chunker.build_chunks(sections)
    Path("chunks.json").write_text(json.dumps({"parents": parents, "children": children},
                                              indent=1, ensure_ascii=False), encoding="utf-8")
    indexer.build_index()
    load_pipeline.clear()
    return len(parents), len(children)


@st.cache_resource
def load_pipeline():
    import answer
    import retriever
    importlib.reload(retriever)   # pick up a fresh chunks.json after a rebuild
    importlib.reload(answer)
    return answer


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("📁 Documents")
    files = sorted(p for p in DATA.iterdir() if p.is_file()) if DATA.exists() else []
    icons = {".docx": "📝", ".pdf": "📕", ".xlsx": "📊", ".pptx": "📽️", ".txt": "📄", ".png": "🖼️", ".jpg": "🖼️"}
    for p in files:
        st.write(f"{icons.get(p.suffix.lower(), '📎')} {p.name}")

    st.divider()
    uploads = st.file_uploader("Add files", accept_multiple_files=True,
                               type=["docx", "pdf", "xlsx", "pptx", "txt", "png", "jpg", "jpeg"])
    if uploads and st.button("Save uploaded files"):
        for u in uploads:
            (DATA / u.name).write_bytes(u.getbuffer())
        st.success(f"Saved {len(uploads)} file(s). Now click Rebuild index.")

    if st.button("🔄 Rebuild index"):
        with st.spinner("Reading files, chunking and embedding..."):
            n_par, n_child = rebuild_index()
        st.success(f"Index ready: {n_par} parents, {n_child} children")

    st.divider()
    st.caption("Try: credit card refund policy · give me the balance sheet · "
               "ICU charges per day · cheque book charges for senior citizens · "
               "knee replacement cost and insurance waiting period")


# ---------------- chat ----------------
st.title("📄 Smart Document Assistant")
st.caption("Banking + Healthcare · answers only from your documents, with sources")

if not os.path.exists("chroma_db"):
    st.warning("No index yet. Click **Rebuild index** in the sidebar first.")
    st.stop()

answer_mod = load_pipeline()
if "history" not in st.session_state:
    st.session_state.history = []


def render(result):
    st.markdown(result["answer"])
    badges = {"static": "🟦 static (no search)", "dynamic": "🟩 dynamic (RAG)", "blocked": "🟥 blocked"}
    meta = badges.get(result["route"], result["route"])
    if result.get("pii"):
        meta += f" · 🔒 masked: {', '.join(result['pii'])}"
    st.caption(meta)
    if result["sources"]:
        st.markdown("**Sources:** " + " · ".join(f"[{s['n']}] {s['source']} — {s['location']}"
                                                 for s in result["sources"]))
    if result.get("context"):
        with st.expander("Show retrieved context"):
            for i, c in enumerate(result["context"], start=1):
                st.markdown(f"**[{i}] {c['source']} — {c['location']}** (score {c['score']})")
                st.text(c["text"][:1500])


for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["q"])
    with st.chat_message("assistant"):
        render(turn["r"])

question = st.chat_input("Ask a question about the documents...")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            result = answer_mod.ask(question)
        render(result)
    st.session_state.history.append({"q": question, "r": result})

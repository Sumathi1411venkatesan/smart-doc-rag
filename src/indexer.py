"""
Step 5 - Embeddings + vector index (ChromaDB).

1. Load the child chunks made in Step 4 (chunks.json).
2. Turn each child's text into an embedding (a list of 1536 numbers that captures
   its meaning) with OpenAI text-embedding-3-small.
3. Store embedding + text + metadata in ChromaDB, saved on disk in the chroma_db folder.
4. Run a test search so you can see similar meaning = close vectors.

Only CHILDREN go into the vector DB (they are what we search).
PARENTS stay in chunks.json and are looked up by parent_id when answering.
"""
import json
import os
import shutil

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

EMBED_MODEL = "text-embedding-3-small"
DB_PATH = "chroma_db"
COLLECTION = "smart_docs"
BATCH = 100

_client = None


def openai_client():
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def embed(texts):
    """Embed a list of texts in batches. Returns a list of vectors in the same order."""
    vectors = []
    for i in range(0, len(texts), BATCH):
        resp = openai_client().embeddings.create(model=EMBED_MODEL, input=texts[i:i + BATCH])
        vectors.extend(d.embedding for d in resp.data)
    return vectors


def get_collection():
    """Open the saved collection (used by retrieval in the next steps)."""
    return chromadb.PersistentClient(path=DB_PATH).get_collection(COLLECTION)


def build_index(chunks_file="chunks.json"):
    data = json.load(open(chunks_file, encoding="utf-8"))
    children = data["children"]

    # start fresh every time, so old chunks never mix with new ones
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
    client = chromadb.PersistentClient(path=DB_PATH)
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    print(f"Embedding {len(children)} child chunks with {EMBED_MODEL} ...")
    vectors = embed([c["text"] for c in children])
    col.add(
        ids=[c["child_id"] for c in children],
        embeddings=vectors,
        documents=[c["text"] for c in children],
        metadatas=[{k: c[k] for k in ("parent_id", "source", "location", "kind", "domain", "file_type")}
                   for c in children],
    )
    print(f"Stored {col.count()} vectors in {DB_PATH}/ (collection '{COLLECTION}')")
    return col


def test_search(col, question, k=3):
    res = col.query(query_embeddings=embed([question]), n_results=k)
    print(f"\nQ: {question}")
    for cid, meta, dist in zip(res["ids"][0], res["metadatas"][0], res["distances"][0]):
        print(f"  {1 - dist:.2f}  {meta['source']} | {meta['location']}  ({cid})")


if __name__ == "__main__":
    col = build_index()
    # similarity score: 1.00 = same meaning, lower = less related
    for q in ["credit card refund policy",
              "give me the balance sheet",
              "how much is ICU per day in the hospital",
              "cheque book charges",
              "when should high risk customers do re-KYC"]:
        test_search(col, q)

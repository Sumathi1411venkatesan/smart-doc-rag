"""
Step 6b - Hybrid retrieval: vector search + keyword search (BM25), merged with RRF.

Why hybrid?
- VECTOR search understands meaning: "money back on card" finds "Refund Policy".
- KEYWORD search (BM25) is exact: codes and numbers like "CTR", "FIU-IND", "Q3", "ICU".
- Using both catches what either one alone would miss.

Steps for one question:
1. Vector search in ChromaDB (top 10 children), filtered by domain from the intent.
2. BM25 keyword search over the same children (top 10), same filter.
3. Merge both lists with Reciprocal Rank Fusion: score = sum of 1 / (60 + rank).
4. If the user wants numbers, give table and image chunks a small boost
   (images are often charts or scanned tables full of numbers).
5. Map children to their PARENT chunks, remove duplicates, return the top parents.
"""
import json
import math
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from indexer import embed, get_collection

TOP_EACH = 10      # children taken from each search
TOP_PARENTS = 3    # parents sent to the LLM
RRF_K = 60
TABLE_BOOST = 1.2

_data = json.load(open("chunks.json", encoding="utf-8"))
CHILDREN = _data["children"]
PARENTS = {p["parent_id"]: p for p in _data["parents"]}


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Small BM25 keyword index. Scores a chunk higher when it contains the question's
    rare words many times, and adjusts for chunk length."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg_len = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(w for d in self.docs for w in set(d))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query):
        q = tokenize(query)
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg_len))
            out.append(s)
        return out


_bm25 = BM25([c["text"] for c in CHILDREN])


def vector_search(question, domain):
    where = {"domain": {"$in": [domain, "general"]}} if domain in ("banking", "healthcare") else None
    res = get_collection().query(query_embeddings=embed([question]), n_results=TOP_EACH, where=where)
    return res["ids"][0]


def keyword_search(question, domain):
    scores = _bm25.scores(question)
    ranked = sorted(range(len(CHILDREN)), key=lambda i: -scores[i])
    out = []
    for i in ranked:
        c = CHILDREN[i]
        if scores[i] <= 0:
            break
        if domain in ("banking", "healthcare") and c["domain"] not in (domain, "general"):
            continue
        out.append(c["child_id"])
        if len(out) == TOP_EACH:
            break
    return out


def retrieve(question, domain="any", wants_numbers=False, top_parents=TOP_PARENTS):
    vec_ids = vector_search(question, domain)
    kw_ids = keyword_search(question, domain)

    # Reciprocal Rank Fusion: a chunk ranked high in either list gets a high score
    fused = Counter()
    for ranked in (vec_ids, kw_ids):
        for rank, cid in enumerate(ranked, start=1):
            fused[cid] += 1 / (RRF_K + rank)

    child_by_id = {c["child_id"]: c for c in CHILDREN}
    if wants_numbers:
        for cid in fused:
            if child_by_id[cid]["kind"] in ("table", "image"):
                fused[cid] *= TABLE_BOOST

    # children -> parents (keep the best score per parent)
    parent_scores = Counter()
    for cid, s in fused.items():
        pid = child_by_id[cid]["parent_id"]
        parent_scores[pid] = max(parent_scores[pid], s)

    results = []
    for pid, s in parent_scores.most_common(top_parents):
        p = PARENTS[pid]
        results.append({"parent_id": pid, "score": round(s, 4), "source": p["source"],
                        "location": p["location"], "kind": p["kind"], "text": p["text"],
                        "in_vector": any(child_by_id[c]["parent_id"] == pid for c in vec_ids),
                        "in_keyword": any(child_by_id[c]["parent_id"] == pid for c in kw_ids)})
    return results


if __name__ == "__main__":
    from guard import detect_intent, security_check

    for q in ["credit card refund policy", "give me the balance sheet", "ICU charges per day",
              "When is the CTR report due to FIU-IND?", "money back if I close my card early",
              "knee replacement package price and how long to wait under insurance"]:
        ok, clean, _ = security_check(q)
        intent = detect_intent(clean)
        print(f"\nQ: {q}\n   intent: {intent}")
        for r in retrieve(clean, intent.get("domain", "any"), intent.get("wants_numbers", False)):
            found_by = "+".join(n for n, f in (("vector", r["in_vector"]), ("keyword", r["in_keyword"])) if f)
            print(f"   {r['score']:.4f}  {r['source']} | {r['location']}  [{found_by}]")

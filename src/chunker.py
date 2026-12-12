"""
Step 4 - Parent-child chunking with metadata.

Why parent-child?
- Small CHILD chunks (about 400 characters) are good for SEARCH: one idea per chunk,
  so the embedding is sharp and matches the question well.
- Big PARENT chunks (the whole section / table / slide) are good for ANSWERING:
  the LLM gets full context, not half a sentence or half a table.
- We search on children, then send the matching child's parent to the LLM.

Tables are special: every child keeps the table's header row, so a child like
"| Deposits | 48900 |" still knows which columns it belongs to.

Parsed sections are cached in parsed_sections.json, so images are read by the
vision model only once (saves time and money). Delete the file to re-parse.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from parsers import parse_folder

CACHE = Path("parsed_sections.json")
CHUNKS_FILE = Path("chunks.json")

CHILD_SIZE = 400       # characters per child chunk for text
CHILD_OVERLAP = 80     # overlap so a sentence cut at the edge is not lost
TABLE_ROWS_PER_CHILD = 4


def load_sections(folder="data"):
    if CACHE.exists():
        print(f"Using cached sections from {CACHE} (delete it to re-parse)")
        return json.loads(CACHE.read_text(encoding="utf-8"))
    sections = parse_folder(folder)
    CACHE.write_text(json.dumps(sections, indent=1, ensure_ascii=False), encoding="utf-8")
    return sections


def split_text(text, size=CHILD_SIZE, overlap=CHILD_OVERLAP):
    """Split text into overlapping pieces, cutting at a sentence or line end when possible."""
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind(". ", start, end), text.rfind("\n", start, end))
            if cut > start + size // 2:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return [p for p in pieces if p]


def split_table(text, rows_per_child=TABLE_ROWS_PER_CHILD):
    """Split a markdown table into groups of rows. Every group repeats the title and header."""
    lines = text.splitlines()
    title = [l for l in lines if not l.startswith("|")]
    table = [l for l in lines if l.startswith("|")]
    if len(table) <= 2 + rows_per_child:
        return [text]
    header, body = table[:2], table[2:]
    return ["\n".join(title + header + body[i:i + rows_per_child])
            for i in range(0, len(body), rows_per_child)]


def build_chunks(sections):
    parents, children = [], []
    for p_idx, sec in enumerate(sections):
        parent_id = f"P{p_idx:04d}"
        meta = {"source": sec["source"], "location": sec["location"],
                "kind": sec["kind"], "domain": sec["domain"],
                "file_type": Path(sec["source"]).suffix.lstrip(".")}
        parents.append({"parent_id": parent_id, "text": sec["text"], **meta})

        pieces = split_table(sec["text"]) if sec["kind"] == "table" else split_text(sec["text"])
        for c_idx, piece in enumerate(pieces):
            # put file + location in front of the child text, so search also matches on them
            header = f"[{sec['source']} | {sec['location']}]\n"
            children.append({"child_id": f"{parent_id}-C{c_idx:02d}", "parent_id": parent_id,
                             "text": header + piece, **meta})
    return parents, children


if __name__ == "__main__":
    sections = load_sections("data")
    parents, children = build_chunks(sections)
    CHUNKS_FILE.write_text(json.dumps({"parents": parents, "children": children},
                                      indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"\nParents : {len(parents)}")
    print(f"Children: {len(children)}")
    by_type = {}
    for c in children:
        by_type[c["file_type"]] = by_type.get(c["file_type"], 0) + 1
    print("Children by file type:", by_type)
    print(f"Saved to {CHUNKS_FILE}\n")

    # show one parent with its children so you can see the idea
    example = next(p for p in parents if p["kind"] == "table" and "Balance" in p["location"])
    kids = [c for c in children if c["parent_id"] == example["parent_id"]]
    print(f"=== Example PARENT {example['parent_id']} | {example['source']} | {example['location']} ===")
    print(example["text"][:600])
    print(f"\n=== Its {len(kids)} CHILDREN ===")
    for k in kids:
        print(f"--- {k['child_id']} ---\n{k['text']}\n")

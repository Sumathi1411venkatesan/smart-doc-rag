"""
Step 3 - Parsers: read every file type in the data folder.

Each parser returns a list of "sections". A section is one logical piece
of a document (a heading's text, a table, a slide, an Excel sheet, a PDF
page, an image). Sections become PARENT chunks in Step 4.

Section format:
{
    "text":     the content (tables are converted to markdown),
    "source":   file name,
    "location": where it is inside the file (page 2 / sheet "Balance Sheet" / slide 3 / section heading),
    "kind":     "text" | "table" | "image",
    "domain":   "banking" | "healthcare" | "general",
}
"""
import base64
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

SUPPORTED = {".docx", ".pdf", ".xlsx", ".pptx", ".txt", ".png", ".jpg", ".jpeg"}

BANKING_WORDS = ["bank", "loan", "deposit", "kyc", "aml", "credit card", "balance sheet",
                 "interest", "npa", "branch", "cheque", "fixed deposit"]
HEALTH_WORDS = ["hospital", "patient", "insurance", "claim", "icu", "surgery", "discharge",
                "health", "doctor", "maternity", "tariff"]


# ---------- helpers ----------
def detect_domain(text: str) -> str:
    """Simple keyword vote: is this content about banking or healthcare?"""
    t = text.lower()
    bank = sum(t.count(w) for w in BANKING_WORDS)
    health = sum(t.count(w) for w in HEALTH_WORDS)
    if bank == health == 0:
        return "general"
    return "banking" if bank >= health else "healthcare"


def rows_to_markdown(rows) -> str:
    """Turn a table (list of rows) into a markdown table, so the LLM can read rows and columns."""
    rows = [["" if c is None else str(c).strip() for c in r] for r in rows if r and any(c not in (None, "") for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def make(text, source, location, kind):
    return {"text": text.strip(), "source": source, "location": location,
            "kind": kind, "domain": detect_domain(source + " " + text)}


def describe_image(image_bytes: bytes, source: str, ext: str = "png") -> str:
    """Use an OpenAI vision model to read an image: all visible text, tables and chart values."""
    if not os.getenv("OPENAI_API_KEY"):
        return f"[Image in {source}: set OPENAI_API_KEY to read image content]"
    from openai import OpenAI
    client = OpenAI()
    b64 = base64.b64encode(image_bytes).decode()
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": (
                "Extract everything useful from this image for a document search system. "
                "Write all visible text exactly. If there is a table, write it as a markdown table. "
                "If there is a chart, give its title and every value shown. No extra commentary.")},
            {"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{b64}"}},
        ]}],
    )
    return resp.choices[0].message.content


# ---------- one parser per file type ----------
def parse_docx(path: Path):
    """Word: walk paragraphs and tables in reading order, group text under its heading,
    keep every table as its own section, and read embedded images in place."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(path)
    sections, heading, buffer = [], "Introduction", []
    has_image = [False]

    def flush():
        if buffer:
            kind = "image" if has_image[0] else "text"
            sections.append(make(f"{heading}\n" + "\n".join(buffer), path.name, f"section: {heading}", kind))
            buffer.clear()
            has_image[0] = False

    for block in doc.element.body.iterchildren():
        tag = block.tag.split("}")[-1]
        if tag == "p":
            p = Paragraph(block, doc)
            text = p.text.strip()
            if p.style.name.lower().startswith(("heading", "title")) and text:
                flush()
                heading = text
            elif text:
                buffer.append(text)
            # An image (chart, scanned table) is kept INSIDE the section where it appears,
            # so its numbers stay next to the heading and text that explain them.
            for rid in block.xpath(".//a:blip/@r:embed"):
                part = doc.part.related_parts[rid]
                ext = part.content_type.split("/")[-1]
                buffer.append(f"[Image in this section]\n{describe_image(part.blob, path.name, ext)}")
                has_image[0] = True
        elif tag == "tbl":
            flush()
            t = Table(block, doc)
            md = rows_to_markdown([[c.text for c in r.cells] for r in t.rows])
            if md:
                sections.append(make(f"Table under '{heading}':\n{md}", path.name, f"table: {heading}", "table"))
    flush()
    return sections


def parse_pdf(path: Path):
    """PDF: text of each page, plus every table on the page as markdown."""
    import pdfplumber
    sections = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                sections.append(make(text, path.name, f"page {i}", "text"))
            for t in page.extract_tables():
                md = rows_to_markdown(t)
                if md:
                    sections.append(make(f"Table on page {i}:\n{md}", path.name, f"page {i} table", "table"))
    return sections


def parse_xlsx(path: Path):
    """Excel: every sheet becomes one table section (sheet name = location)."""
    from openpyxl import load_workbook
    wb = load_workbook(path, data_only=True)
    sections = []
    for ws in wb.worksheets:
        md = rows_to_markdown(list(ws.iter_rows(values_only=True)))
        if md:
            sections.append(make(f"Excel sheet '{ws.title}':\n{md}", path.name, f"sheet: {ws.title}", "table"))
    return sections


def parse_pptx(path: Path):
    """PowerPoint: one section per slide, text boxes plus tables."""
    from pptx import Presentation
    prs = Presentation(path)
    sections = []
    for i, slide in enumerate(prs.slides, start=1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                parts.append(shape.text_frame.text.strip())
            if getattr(shape, "has_table", False) and shape.has_table:
                parts.append(rows_to_markdown([[c.text for c in r.cells] for r in shape.table.rows]))
            if shape.shape_type == 13:  # picture
                parts.append(describe_image(shape.image.blob, path.name, shape.image.ext))
        if parts:
            kind = "table" if any(p.startswith("|") for p in parts) else "text"
            sections.append(make(f"Slide {i}:\n" + "\n".join(parts), path.name, f"slide {i}", kind))
    return sections


def parse_txt(path: Path):
    """Text file: split on blank-line paragraphs that start with a numbered heading."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    sections, current, title = [], [], "Introduction"
    for line in text.splitlines():
        s = line.strip()
        if s[:2].rstrip(".").isdigit() and s.isupper():  # e.g. "4. CASH TRANSACTION REPORTING"
            if current:
                sections.append(make(f"{title}\n" + "\n".join(current), path.name, f"section: {title}", "text"))
            title, current = s, []
        elif s:
            current.append(s)
    if current:
        sections.append(make(f"{title}\n" + "\n".join(current), path.name, f"section: {title}", "text"))
    return sections


def parse_image(path: Path):
    """Image file (scanned notice, photo of a table): read it with the vision model."""
    text = describe_image(path.read_bytes(), path.name, path.suffix.lstrip(".").replace("jpg", "jpeg"))
    return [make(text, path.name, "whole image", "image")]


PARSERS = {".docx": parse_docx, ".pdf": parse_pdf, ".xlsx": parse_xlsx, ".pptx": parse_pptx,
           ".txt": parse_txt, ".png": parse_image, ".jpg": parse_image, ".jpeg": parse_image}


def parse_folder(folder="data"):
    """Read every supported file in the folder. Unsupported or broken files are skipped, not fatal."""
    all_sections = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in SUPPORTED:
            print(f"  skip (unsupported): {path.name}")
            continue
        try:
            secs = PARSERS[path.suffix.lower()](path)
            all_sections.extend(secs)
            print(f"  {path.name}: {len(secs)} sections")
        except Exception as e:
            print(f"  ERROR reading {path.name}: {e}")
    return all_sections


if __name__ == "__main__":
    secs = parse_folder("data")
    print(f"\nTotal sections: {len(secs)}\n")
    # show a few examples so you can see what each parser produced
    shown = set()
    for s in secs:
        if s["kind"] not in shown:
            shown.add(s["kind"])
            print(f"--- {s['kind'].upper()} | {s['source']} | {s['location']} | {s['domain']} ---")
            print(s["text"][:400], "\n")

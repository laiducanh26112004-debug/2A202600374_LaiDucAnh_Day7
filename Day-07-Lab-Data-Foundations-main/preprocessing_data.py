import fitz  # PyMuPDF
import re
import json
import os
from pathlib import Path

INPUT_FOLDER = "pdfs"
OUTPUT_JSON = "law_rag.json"


# =========================
# CLEAN TEXT
# =========================
def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# =========================
# EXTRACT FULL PDF TEXT
# =========================
def extract_full_text(doc):
    all_text = []

    for page in doc:
        text = page.get_text("text")
        if text:
            all_text.append(text)

    return clean_text("\n".join(all_text))


# =========================
# LOAD OLD DATA
# =========================
def load_existing():
    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


# =========================
# BUILD DOC (1 PDF = 1 DOC)
# =========================
def build_doc(pdf_path, start_idx):
    doc = fitz.open(pdf_path)

    content = extract_full_text(doc)

    return {
        "id": f"law_{start_idx}",
        "law_name": pdf_path.name,
        "content": content,
        "page_count": len(doc),
        "metadata": {
            "source": pdf_path.name,
            "page_count": len(doc),
            "type": "full_document"
        }
    }


# =========================
# MAIN
# =========================
def main():
    print("📂 Loading existing data...")
    existing_docs = load_existing()
    start_idx = len(existing_docs)

    all_new_docs = []

    pdf_files = list(Path(INPUT_FOLDER).glob("*.pdf"))

    print(f"📄 Found {len(pdf_files)} PDFs")

    for pdf_path in pdf_files:
        print(f"🔍 Processing: {pdf_path.name}")

        doc = build_doc(pdf_path, start_idx)
        start_idx += 1

        all_new_docs.append(doc)

    print(f"✅ Total new docs: {len(all_new_docs)}")

    # merge
    final_docs = existing_docs + all_new_docs

    print("💾 Saving JSON...")
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(final_docs, f, indent=2, ensure_ascii=False)

    print("🚀 DONE")


if __name__ == "__main__":
    main()
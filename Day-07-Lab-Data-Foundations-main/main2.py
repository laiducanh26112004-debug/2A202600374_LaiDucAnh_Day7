from __future__ import annotations

import os
import re
import json
import math
import requests
from pathlib import Path
from typing import List, Dict, Any

import fitz
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI
import uvicorn


# =========================
# CONFIG
# =========================
load_dotenv()

INPUT_FOLDER = "pdfs"
STORE_PATH = "vector_store.json"

TOP_K_DOC = 2
TOP_K_CHUNK = 8

EMBED_MODEL = "all-MiniLM-L6-v2"

LLM_API = "groq"  # groq / openai
API_KEY = "your_key"
API_URL = "https://api.groq.com/openai/v1"


# =========================
# EMBEDDING
# =========================
print("🔄 Loading embedding model...")
embedder = SentenceTransformer(EMBED_MODEL)


def embed(text: str):
    return embedder.encode(text).tolist()


def cosine(a, b):
    dot = sum(i*j for i, j in zip(a, b))
    na = math.sqrt(sum(i*i for i in a))
    nb = math.sqrt(sum(i*i for i in b))
    return dot / (na * nb + 1e-9)


# =========================
# VECTOR STORE
# =========================
class VectorStore:
    def __init__(self):
        self.data = []

    def add(self, docs):
        for d in docs:
            d["embedding"] = embed(d["content"])
            self.data.append(d)

    def save(self):
        with open(STORE_PATH, "w", encoding="utf-8") as f:
            json.dump(self.data, f)

    def load(self):
        if os.path.exists(STORE_PATH):
            with open(STORE_PATH, "r", encoding="utf-8") as f:
                self.data = json.load(f)

    def search(self, query, top_k=5, level=None):
        q_emb = embed(query)

        results = []
        for d in self.data:
            if level and d["metadata"]["level"] != level:
                continue

            score = cosine(q_emb, d["embedding"])

            # keyword bonus
            if query.lower() in d["content"].lower():
                score += 0.1

            results.append((score, d))

        results.sort(key=lambda x: x[0], reverse=True)
        return [r[1] | {"score": r[0]} for r in results[:top_k]]


# =========================
# PDF PARSER
# =========================
def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def detect(line):
    if re.match(r"^Chương\s+[IVXLC]+", line):
        return "chapter", line
    if re.match(r"^Điều\s+\d+", line):
        return "article", line
    return None, None


def parse_pdf(doc, source):
    chunks = []
    chapter = None
    article = None
    buffer = []

    for page in doc:
        for line in page.get_text().split("\n"):
            line = line.strip()
            if not line:
                continue

            typ, val = detect(line)

            if typ == "chapter":
                chapter = val

            elif typ == "article":
                if article and buffer:
                    chunks.append({
                        "chapter": chapter,
                        "article": article,
                        "content": clean(" ".join(buffer)),
                        "source": source
                    })
                article = val
                buffer = []

            elif article:
                buffer.append(line)

    return chunks


# =========================
# BUILD DOCS (HIERARCHY)
# =========================
def build_docs(pdf_path, idx):
    doc = fitz.open(pdf_path)

    docs = []

    full_text = clean("\n".join(p.get_text() for p in doc))

    # level 1
    docs.append({
        "id": f"doc_{idx}",
        "content": full_text[:3000],
        "metadata": {
            "level": "document",
            "source": pdf_path.name
        }
    })

    idx += 1

    # level 2
    chunks = parse_pdf(doc, pdf_path.name)

    for c in chunks:
        docs.append({
            "id": f"chunk_{idx}",
            "content": f"{c['article']} {c['content']}",
            "metadata": {
                "level": "chunk",
                "source": c["source"],
                "chapter": c["chapter"],
                "article": c["article"]
            }
        })
        idx += 1

    return docs


# =========================
# LLM CALL
# =========================
from groq import Groq

import re

def remove_think(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

def call_llm(prompt):
    if not API_KEY or not API_URL:
        return "❌ Missing API config (.env)"

    try:
        # 🔥 client (Groq/OpenAI compatible)
        client = Groq(
    api_key=API_KEY,
)

        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            model="qwen/qwen3-32b",
        )
        response = chat_completion.choices[0].message.content
        response = remove_think(response)  # remove extra quotes if any
        print(response)

    except Exception as e:
        return f"❌ LLM ERROR: {str(e)}"
# =========================
# RAG PIPELINE
# =========================
def rag(query, store: VectorStore):
    docs = store.search(query, TOP_K_DOC, level="document")
    chunks = store.search(query, TOP_K_CHUNK, level="chunk")

    context = "\n\n".join(c["content"] for c in chunks)

    prompt = f"""
Bạn là trợ lý pháp lý.

Câu hỏi: {query}

Context:
{context}

Trả lời chính xác, trích dẫn Điều nếu có.
Nói rõ nguồn mình sử dụng.
Không trả lời nếu không tìm thấy thông tin trong context.
Không nói ra suy nghĩ.
"""

    return call_llm(prompt)


# =========================
# BUILD STORE
# =========================
def build_store():
    store = VectorStore()
    store.load()

    if store.data:
        print("⚡ Loaded existing store")
        return store

    print("🔄 Building new store...")
    idx = 0

    for pdf in Path(INPUT_FOLDER).glob("*.pdf"):
        print("📄", pdf.name)
        docs = build_docs(pdf, idx)
        idx += len(docs)
        store.add(docs)

    store.save()
    return store


# =========================
# FASTAPI
# =========================
app = FastAPI()
store = None


@app.on_event("startup")
def startup():
    global store
    store = build_store()


@app.get("/chat")
def chat(q: str):
    return {"answer": rag(q, store)}


# =========================
# CLI
# =========================
def cli():
    global store
    store = build_store()

    while True:
        q = input("\n👉 Ask: ")
        if q in ["exit", "quit"]:
            break

        print(rag(q, store))


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    mode = input("Mode (cli/api): ").strip()

    if mode == "api":
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        cli()
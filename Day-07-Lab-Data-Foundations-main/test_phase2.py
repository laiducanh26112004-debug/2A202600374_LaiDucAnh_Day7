from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

# Thêm đường dẫn để import các module từ src
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

from src.chunking import (
    FixedSizeChunker,
    RecursiveChunker,
    SentenceChunker,
)
from src.embeddings import MockEmbedder, LocalEmbedder, OpenAIEmbedder
from src.models import Document
from src.store import EmbeddingStore

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chunking strategy evaluation with JSON input")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--local", action="store_true", help="Use LocalEmbedder")
    group.add_argument("--openai", action="store_true", help="Use OpenAIEmbedder")
    parser.add_argument("--input", type=str, default="data.json", help="Path to JSON file")
    parser.add_argument("--top-k", type=int, default=3, help="Retrieval top-k")
    parser.add_argument("--chunk-size", type=int, default=800, help="chunk_size for chunkers")
    return parser.parse_args()

# ---------------------------------------------------------------------------
# Evaluation queries
# ---------------------------------------------------------------------------

QUERIES: list[dict] = [
    {"question": "Vốn điều lệ của công ty trách nhiệm hữu hạn được quy định như thế nào?", "keywords": ["vốn điều lệ", "góp vốn", "tài sản"]},
    {"question": "Điều kiện để nam nữ kết hôn hợp pháp là gì?", "keywords": ["tự nguyện", "độ tuổi", "kết hôn"]},
    {"question": "Thời hạn sở hữu nhà chung cư được xác định như thế nào?", "keywords": ["thời hạn", "chung cư", "sở hữu"]},
    {"question": "Học sinh được hưởng những chính sách ưu tiên nào trong giáo dục?", "keywords": ["ưu tiên", "chính sách", "học bổng"]}
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SENTENCE_END = re.compile(r"[.!?…]\s*$")

def chunk_stats(chunks: list[str]) -> dict:
    if not chunks:
        return {"n": 0, "avg": 0.0, "boundary_pct": 0.0}
    lengths = [len(c) for c in chunks]
    boundary_count = sum(1 for c in chunks if _SENTENCE_END.search(c))
    return {
        "n": len(lengths),
        "avg": statistics.mean(lengths),
        "boundary_pct": boundary_count / len(lengths) * 100,
    }

def keyword_hit(results: list[dict], keywords: list[str]) -> bool:
    for r in results:
        content_lower = r["content"].lower()
        if any(kw.lower() in content_lower for kw in keywords):
            return True
    return False

def evaluate_retrieval(store: EmbeddingStore, queries: list[dict], top_k: int) -> dict:
    hits = []
    for q in queries:
        results = store.search(q["question"], top_k=top_k)
        hits.append(keyword_hit(results, q["keywords"]))
    return {"keyword_hit_rate": (sum(hits) / len(hits) * 100) if hits else 0}

def build_store(chunks: list[str], embedder, collection_name: str) -> EmbeddingStore:
    docs = [Document(id=f"{collection_name}_{i}", content=c) for i, c in enumerate(chunks)]
    store = EmbeddingStore(collection_name=collection_name, embedding_fn=embedder)
    store.add_documents(docs)
    return store

# ---------------------------------------------------------------------------
# Main Logic
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    
    # 1. Embedder selection
    if args.openai:
        embedder = OpenAIEmbedder()
    elif args.local:
        embedder = LocalEmbedder()
    else:
        embedder = MockEmbedder()

    # 2. Load JSON Data
    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f"ERROR: File {input_path} not found.")

    with open(input_path, "r", encoding="utf-8") as f:
        data_list = json.load(f)
    
    law_item = data_list[0] 
    text = law_item.get("content", "")
    law_name = law_item.get("law_name", "Unknown Law")

    # 3. Define strategies
    strategies = [
        ("FixedSizeChunker (`fixed_size`)", FixedSizeChunker(chunk_size=args.chunk_size, overlap=80)),
        ("SentenceChunker (`by_sentences`)", SentenceChunker(max_sentences_per_chunk=3)),
        ("RecursiveChunker (`recursive`)", RecursiveChunker(separators=["\nĐiều", "\n\n", ". "], chunk_size=args.chunk_size)),
    ]

    # 4. Process
    results = []
    print(f"\n[INFO] Evaluating {law_name}...")

    for name, chunker in strategies:
        chunks = chunker.chunk(text)
        stats = chunk_stats(chunks)
        store = build_store(chunks, embedder, f"eval_{name[:10].lower()}")
        ret = evaluate_retrieval(store, QUERIES, args.top_k)

        # Xác định context preservation dựa trên boundary_pct
        if stats["boundary_pct"] > 90:
            context_note = "**High.** Hầu hết các đoạn kết thúc đúng dấu câu."
        elif stats["boundary_pct"] > 10:
            context_note = "**Medium.** Bảo tồn ngữ cảnh ở mức trung bình."
        else:
            context_note = "**Low.** Cắt ngang câu, ngữ cảnh bị phân mảnh."

        results.append({
            "law": law_name,
            "strategy": name,
            "count": stats["n"],
            "avg": int(stats["avg"]),
            "context": context_note
        })

    # 5. Export Markdown Table
    print("\n### Bảng So Sánh Các Chiến Thuật Chunking\n")
    print("| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |")
    print("|:---|:---|:---:|:---:|:---|")
    for r in results:
        print(f"| **{r['law']}** | {r['strategy']} | {r['count']} | {r['avg']} | {r['context']} |")

if __name__ == "__main__":
    main()
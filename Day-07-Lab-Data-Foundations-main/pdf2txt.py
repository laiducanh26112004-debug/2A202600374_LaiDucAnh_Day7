import json

INPUT_JSON = "law_rag.json"
OUTPUT_TXT = "law_rag.txt"


def convert_json_to_txt():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        docs = json.load(f)

    lines = []

    for d in docs:
        block = []

        # metadata header (rất quan trọng cho RAG)
        block.append(f"LAW: {d.get('law_name', '')}")
        block.append(f"CHAPTER: {d.get('chapter', '')}")
        block.append(f"ARTICLE: {d.get('article', '')}")
        block.append(f"PAGES: {d.get('page_range', '')}")
        block.append("")

        # content
        block.append(d.get("content", ""))

        # separator giữa các document
        block.append("\n" + "="*80 + "\n")

        lines.append("\n".join(block))

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"✅ Saved to {OUTPUT_TXT}")


if __name__ == "__main__":
    convert_json_to_txt()
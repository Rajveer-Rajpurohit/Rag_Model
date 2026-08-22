# rag/chunker.py
import json
import re
from pathlib import Path
from typing import List, Dict, Any

INPUT_PATH = Path("data/processed/retrieval_source_50k.jsonl")
OUTPUT_PATH = Path("data/processed/chunks_selected.jsonl")


def split_sentences(text: str) -> List[str]:
    """Splits Hindi (danda ।) and English (.!?) without destroying text boundaries."""
    sentences = re.split(r'(?<=[।!?.\n])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_passage(
    chunk_base_id: str,
    query_id: Any,
    text: str,
    is_selected: int,
    strategy: str = "sentence_grouping",
    max_chars: int = 600,
    overlap_chars: int = 100
) -> List[Dict[str, Any]]:
    """
    Implements all 3 required strategies in a single codebase:
    - 'native': 1 passage -> 1 chunk (baseline)
    - 'sentence_grouping': Group sentences up to max_chars (preserves linguistic units)
    - 'fixed_overlap': Character-based sliding window with overlap (boundary-agnostic)
    """
    text = text.strip()
    if not text:
        return []

    # Strategy A: Native passage
    if strategy == "native" or len(text) <= max_chars:
        return [{
            "chunk_id": f"{chunk_base_id}_c0",
            "query_id": query_id,
            "text": text,
            "is_selected": is_selected,
            "strategy": strategy
        }]

    chunks = []
    # Strategy B: Sentence Grouping
    if strategy == "sentence_grouping":
        sentences = split_sentences(text)
        current_chunk = []
        current_len = 0
        idx = 0
        for sent in sentences:
            if current_len + len(sent) > max_chars and current_chunk:
                chunks.append({
                    "chunk_id": f"{chunk_base_id}_c{idx}",
                    "query_id": query_id,
                    "text": " ".join(current_chunk),
                    "is_selected": is_selected,
                    "strategy": strategy
                })
                idx += 1
                current_chunk = [sent]
                current_len = len(sent)
            else:
                current_chunk.append(sent)
                current_len += len(sent) + 1
        if current_chunk:
            chunks.append({
                "chunk_id": f"{chunk_base_id}_c{idx}",
                "query_id": query_id,
                "text": " ".join(current_chunk),
                "is_selected": is_selected,
                "strategy": strategy
            })

    # Strategy C: Fixed-size with Overlap
    elif strategy == "fixed_overlap":
        step = max_chars - overlap_chars
        idx = 0
        for i in range(0, len(text), step):
            sub_text = text[i: i + max_chars]
            chunks.append({
                "chunk_id": f"{chunk_base_id}_c{idx}",
                "query_id": query_id,
                "text": sub_text,
                "is_selected": is_selected,
                "strategy": strategy
            })
            idx += 1
            if i + max_chars >= len(text):
                break

    return chunks


def build_chunks(strategy: str = "sentence_grouping"):
    print(f"Executing chunking strategy: {strategy}...")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    total_records = 0
    total_chunks = 0

    with open(INPUT_PATH, "r", encoding="utf-8") as fin, open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
        for line in fin:
            record = json.loads(line)
            q_id = record.get("query_id")
            passages = record.get("passages", [])

            for p_idx, p in enumerate(passages):
                # Prefer Hindi translated passage; fallback to English
                text = (p.get("hindi") or p.get("english") or "").strip()
                if not text:
                    continue

                base_id = f"q{q_id}_p{p.get('passage_id', p_idx)}"
                is_selected = int(p.get("is_selected", 0))

                chunks = chunk_passage(
                    base_id, q_id, text, is_selected, strategy=strategy)
                for chunk in chunks:
                    fout.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                    total_chunks += 1

            total_records += 1

    print(
        f"Completed: Processed {total_records:,} rows into {total_chunks:,} chunks.")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    import sys
    chosen_strategy = sys.argv[1] if len(sys.argv) > 1 else "sentence_grouping"
    build_chunks(strategy=chosen_strategy)

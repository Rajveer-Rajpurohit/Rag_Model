# rag/build_index.py
import json
import os
from pathlib import Path
import numpy as np
import faiss
import onnxruntime as ort
from transformers import AutoTokenizer
from tqdm import tqdm

ONNX_DIR = Path("data/onnx/multilingual-e5-small")
CHUNKS_PATH = Path("data/processed/chunks_selected.jsonl")
INDEX_PATH = Path("data/index/faiss_index.bin")
METADATA_PATH = Path("data/index/metadata.jsonl")


def build_index(batch_size: int = 64, max_chunks: int = 30_000):
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Configuring optimized ONNX runtime session...")
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 8
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(ONNX_DIR / "model.onnx"),
        sess_options,
        providers=["CPUExecutionProvider"]
    )
    tokenizer = AutoTokenizer.from_pretrained(str(ONNX_DIR))

    print(
        f"Loading first {max_chunks:,} chunks (Render Free 512MB RAM safe)...")
    chunks = []
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= max_chunks:
                break
            chunks.append(json.loads(line))

    total = len(chunks)
    index = faiss.IndexFlatIP(384)

    print(f"Encoding {total:,} passages in batches of {batch_size}...")
    with open(METADATA_PATH, "w", encoding="utf-8") as f_meta:
        for i in tqdm(range(0, total, batch_size)):
            batch = chunks[i: i + batch_size]
            texts = [f"passage: {c['text']}" for c in batch]

            encoded = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="np"
            )

            inputs = {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"]
            }
            if "token_type_ids" in [inp.name for inp in session.get_inputs()]:
                inputs["token_type_ids"] = encoded.get(
                    "token_type_ids", np.zeros_like(encoded["input_ids"]))

            outputs = session.run(None, inputs)

            token_embeddings = outputs[0]
            mask = np.expand_dims(encoded["attention_mask"], -1).astype(float)
            pooled = np.sum(token_embeddings * mask, axis=1) / \
                np.clip(mask.sum(axis=1), 1e-9, None)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            norm_vecs = (pooled / np.clip(norms, 1e-9, None)
                         ).astype(np.float32)

            index.add(norm_vecs)

            for c in batch:
                f_meta.write(json.dumps({
                    "chunk_id": c["chunk_id"],
                    "query_id": c["query_id"],
                    "text": c["text"],
                    "is_selected": c["is_selected"]
                }, ensure_ascii=False) + "\n")

    faiss.write_index(index, str(INDEX_PATH))
    index_size = os.path.getsize(INDEX_PATH) / (1024 * 1024)
    meta_size = os.path.getsize(METADATA_PATH) / (1024 * 1024)
    print(
        f"\nCompleted! Index built: {index.ntotal} vectors ({index_size:.2f} MB | Metadata: {meta_size:.2f} MB)")


if __name__ == "__main__":
    build_index()

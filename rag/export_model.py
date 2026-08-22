# rag/export_model.py
from pathlib import Path
from optimum.onnxruntime import ORTModelForFeatureExtraction
from transformers import AutoTokenizer

MODEL_ID = "intfloat/multilingual-e5-small"
OUTPUT_DIR = Path("data/onnx/multilingual-e5-small")


def export():
    print(f"Downloading '{MODEL_ID}' and converting to ONNX format...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Downloads PyTorch weights from Hugging Face and converts directly to model.onnx
    model = ORTModelForFeatureExtraction.from_pretrained(MODEL_ID, export=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    # Saves ONNX model, tokenizer, and config locally
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"Success: Model exported and saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    export()

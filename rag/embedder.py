from pathlib import Path
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

ONNX_DIR = Path("data/onnx/multilingual-e5-small")


class Embedder:
    def __init__(self, model_dir: Path = ONNX_DIR):
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"),
            providers=["CPUExecutionProvider"]
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    def _mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0]
        input_mask_expanded = np.broadcast_to(
            np.expand_dims(attention_mask, -1), token_embeddings.shape
        ).astype(float)
        sum_embeddings = np.sum(token_embeddings * input_mask_expanded, axis=1)
        sum_mask = np.clip(input_mask_expanded.sum(
            axis=1), a_min=1e-9, a_max=None)
        return sum_embeddings / sum_mask

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, a_min=1e-9, a_max=None)

    def encode_query(self, query: str) -> np.ndarray:
        formatted = f"query: {query.strip()}"
        encoded = self.tokenizer(
            [formatted],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="np"
        )
        inputs = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"]
        }
        if "token_type_ids" in [inp.name for inp in self.session.get_inputs()]:
            inputs["token_type_ids"] = encoded.get(
                "token_type_ids", np.zeros_like(encoded["input_ids"]))

        outputs = self.session.run(None, inputs)
        pooled = self._mean_pooling(outputs, encoded["attention_mask"])
        return self._normalize(pooled).astype(np.float32)

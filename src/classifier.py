"""Lean CPU-only ONNX Runtime + tokenizers classifier (zero PyTorch/transformers overhead)."""
import json
import pathlib
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def format_query(q: dict) -> str:
    aka = ", ".join(q.get("aka") or [])
    year = q.get("year")
    base = f'{q["type"]}: {q["title"]} ({year})' if year else f'{q["type"]}: {q["title"]}'
    return f"{base} | aka: {aka}" if aka else base


class OnnxTitleClassifier:
    def __init__(self, model_dir: str | pathlib.Path, threads: int = 4, threshold: float | None = None):
        p = pathlib.Path(model_dir)
        meta_path = p / "classifier_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.threshold = float(threshold) if threshold is not None else float(self.meta.get("threshold", 0.60))
        self.max_length = int(self.meta.get("max_length", 160))
        self.model_name = p.resolve().name

        onnx_file = next(
            (cand for cand in (p / "model_int8.onnx", p / "model_quantized.onnx", p / "model.onnx") if cand.exists()),
            None,
        )
        if onnx_file is None:
            raise FileNotFoundError(f"No ONNX model found in {p}")

        self.tok = Tokenizer.from_file(str(p / "tokenizer.json"))
        self.tok.enable_truncation(max_length=self.max_length)
        self.tok.enable_padding()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

        # Warmup once on startup so first live search has no JIT delay
        self.score_many([("movie: Warmup (2024)", "Warmup (2024) 1080p.mkv")])

    def score_many(self, pairs: list[tuple[str, str]], batch_size: int = 8) -> list[float]:
        if not pairs:
            return []
        # Sort by combined length so short titles aren't padded to the longest outlier in the batch
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        probs = [0.0] * len(pairs)
        for i in range(0, len(order), batch_size):
            idxs = order[i : i + batch_size]
            chunk = [pairs[j] for j in idxs]
            encs = self.tok.encode_batch(chunk)
            feeds = {
                "input_ids": np.array([e.ids for e in encs], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64),
            }
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
            logits = self.session.run(None, feeds)[0].reshape(-1)
            batch_probs = (1.0 / (1.0 + np.exp(-logits))).tolist()
            for j, p in zip(idxs, batch_probs):
                probs[j] = p
        return probs

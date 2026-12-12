"""Lean CPU-only ONNX Runtime + tokenizers multi-task classifier (zero PyTorch/transformers overhead).

Supports both legacy single-output ONNX models (logits only) and multi-task ONNX models
(logits + 51 release attributes + BIO token tagger for open-vocabulary ripper extraction)
in a single forward pass.
"""
import json
import pathlib
import re
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

_STRIP_EXT_RX = re.compile(r"\.(?:mkv|mp4|avi|m4v|ts|m2ts|wmv|mov|mpg|mpeg|divx|ogm|webm|flv)$", re.I)
_IGNORE_RIPPERS = {"sonarr", "radarr", "cd1", "cd2", "disc1", "disc2", "part1", "part2"}


def format_query(q: dict) -> str:
    aka = ", ".join(q.get("aka") or [])
    year = q.get("year")
    base = f'{q["type"]}: {q["title"]} ({year})' if year else f'{q["type"]}: {q["title"]}'
    return f"{base} | aka: {aka}" if aka else base


def _decode_ripper(release: str, pred_tags: list[int], offsets: list[tuple[int, int]], rel_mask: list[float]) -> str | None:
    best_span = None
    cur_start = cur_end = None
    for tag, (ts, te), rm in zip(pred_tags, offsets, rel_mask):
        if rm < 0.5 or te <= ts:
            if cur_start is not None:
                best_span = (cur_start, cur_end)
                cur_start = cur_end = None
            continue
        if tag == 1:  # B-RIPPER
            if cur_start is not None:
                best_span = (cur_start, cur_end)
            cur_start, cur_end = ts, te
        elif tag == 2:  # I-RIPPER
            if cur_start is not None:
                cur_end = te
            else:
                cur_start, cur_end = ts, te
        else:
            if cur_start is not None:
                best_span = (cur_start, cur_end)
                cur_start = cur_end = None
    if cur_start is not None:
        best_span = (cur_start, cur_end)
    if best_span is None:
        return None
    raw = release[best_span[0] : best_span[1]].strip(" ._-[](){}")
    raw = _STRIP_EXT_RX.sub("", raw).strip(" ._-")
    # Keep safe Radarr/Sonarr release-group characters only
    cleaned = re.sub(r"[^A-Za-z0-9._]", "", raw).strip("._")
    if len(cleaned) < 2 or len(cleaned) > 24 or cleaned.isdigit() or cleaned.lower() in _IGNORE_RIPPERS:
        return None
    return cleaned


class OnnxTitleClassifier:
    def __init__(self, model_dir: str | pathlib.Path, threads: int = 4, threshold: float | None = None):
        p = pathlib.Path(model_dir)
        meta_path = p / "classifier_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.threshold = float(threshold) if threshold is not None else float(self.meta.get("threshold", 0.55))
        self.attr_threshold = float(self.meta.get("attr_threshold", 0.50))
        self.max_length = int(self.meta.get("max_length", 160))
        self.eos_token_id = int(self.meta.get("eos_token_id", 1))
        self.attr_labels: list[str] = list(self.meta.get("attr_labels") or [])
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
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.is_multitask = len(self.output_names) >= 3 and bool(self.attr_labels)

        # Warmup once on startup so first live search has no JIT delay
        self.predict_many([("movie: Warmup (2024)", "Warmup (2024) 1080p.mkv")])

    def _build_release_mask(self, encs) -> np.ndarray:
        seq_len = len(encs[0].ids)
        rm = np.zeros((len(encs), seq_len), dtype=np.float32)
        for row_i, e in enumerate(encs):
            eos_pos = [k for k, tid in enumerate(e.ids) if tid == self.eos_token_id and e.attention_mask[k] == 1]
            if eos_pos:
                s0 = eos_pos[0] + 1
                s1 = eos_pos[1] if len(eos_pos) >= 2 else int(sum(e.attention_mask))
                if s0 < s1:
                    rm[row_i, s0:s1] = 1.0
        return rm

    def predict_many(self, pairs: list[tuple[str, str]], batch_size: int = 8) -> list[dict]:
        """Run single-pass inference returning prob, predicted attrs, and BIO-extracted ripper."""
        if not pairs:
            return []
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        results: list[dict | None] = [None] * len(pairs)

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
            rm = self._build_release_mask(encs) if ("release_mask" in self.input_names or self.is_multitask) else None
            if "release_mask" in self.input_names and rm is not None:
                feeds["release_mask"] = rm

            outs = self.session.run(None, feeds)
            logits = outs[0].reshape(-1)
            batch_probs = (1.0 / (1.0 + np.exp(-logits))).tolist()

            if self.is_multitask and len(outs) >= 3:
                attr_probs = 1.0 / (1.0 + np.exp(-outs[1]))
                tok_preds = outs[2].argmax(axis=-1)
                for k, j in enumerate(idxs):
                    attrs = [self.attr_labels[a_i] for a_i, p_val in enumerate(attr_probs[k]) if p_val >= self.attr_threshold]
                    ripper = _decode_ripper(pairs[j][1], tok_preds[k].tolist(), encs[k].offsets, rm[k].tolist()) if rm is not None else None
                    results[j] = {"prob": float(batch_probs[k]), "attrs": attrs, "ripper": ripper}
            else:
                for k, j in enumerate(idxs):
                    results[j] = {"prob": float(batch_probs[k]), "attrs": [], "ripper": None}

        return [r for r in results if r is not None]

    def score_many(self, pairs: list[tuple[str, str]], batch_size: int = 8) -> list[float]:
        return [r["prob"] for r in self.predict_many(pairs, batch_size=batch_size)]

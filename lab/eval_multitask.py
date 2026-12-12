"""Evaluate multi-task ONNX Head 2 (51 attributes) & Head 3 (BIO ripper) on eval_metadata.json."""
import json
import pathlib
import sys
import time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402


def decode_ripper(release: str, pred_tags: list[int], offsets: list[tuple[int, int]], rel_mask: list[float]) -> str | None:
    best_span = None
    cur_start = cur_end = None
    for tag, (ts, te), rm in zip(pred_tags, offsets, rel_mask):
        if rm < 0.5 or te <= ts:
            if cur_start is not None:
                best_span = (cur_start, cur_end)
                cur_start = cur_end = None
            continue
        if tag == 1:
            if cur_start is not None:
                best_span = (cur_start, cur_end)
            cur_start, cur_end = ts, te
        elif tag == 2:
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
    import re as _re
    raw = release[best_span[0] : best_span[1]].strip(" ._-[](){}")
    raw = _re.sub(r"\.(?:mkv|mp4|avi|m4v|ts|m2ts|wmv|mov|mpg|mpeg|divx|ogm|webm|flv)$", "", raw, flags=_re.I).strip(" ._-")
    return raw if len(raw) >= 2 else None


def main():
    model_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "models" / "mmbert-mt-v13"
    meta = json.loads((model_dir / "classifier_meta.json").read_text(encoding="utf-8"))
    attr_labels = meta["attr_labels"]
    eos_id = int(meta.get("eos_token_id", 1))
    attr_tau = float(meta.get("attr_threshold", 0.5))

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.enable_truncation(max_length=int(meta.get("max_length", 160)))
    tok.enable_padding()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_dir / "model_int8.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    cases = json.loads((HERE / "eval_metadata.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()

    stats = {
        "all": {"tp": 0, "fp": 0, "fn": 0, "rip_ok": 0, "rip_tot": 0, "rip_pos_ok": 0, "rip_pos_tot": 0, "rip_neg_ok": 0, "rip_neg_tot": 0},
        "live_torznab_unseen": {"tp": 0, "fp": 0, "fn": 0, "rip_ok": 0, "rip_tot": 0, "rip_pos_ok": 0, "rip_pos_tot": 0, "rip_neg_ok": 0, "rip_neg_tot": 0},
        "unseen_ripper_synth": {"tp": 0, "fp": 0, "fn": 0, "rip_ok": 0, "rip_tot": 0, "rip_pos_ok": 0, "rip_pos_tot": 0, "rip_neg_ok": 0, "rip_neg_tot": 0},
    }
    rip_misses = []
    attr_misses = []

    bs = 16
    for start in range(0, len(cases), bs):
        chunk = cases[start : start + bs]
        pairs = [(bench.format_encoder_query(c["q"]), c["release"]) for c in chunk]
        encs = tok.encode_batch(pairs)
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        attn = np.array([e.attention_mask for e in encs], dtype=np.int64)
        rm = np.zeros_like(attn, dtype=np.float32)
        for i, e in enumerate(encs):
            eos_pos = [k for k, tid in enumerate(e.ids) if tid == eos_id and e.attention_mask[k] == 1]
            if eos_pos:
                s0 = eos_pos[0] + 1
                s1 = eos_pos[1] if len(eos_pos) >= 2 else int(sum(e.attention_mask))
                if s0 < s1:
                    rm[i, s0:s1] = 1.0
        _, attr_logits, tok_logits = sess.run(None, {"input_ids": ids, "attention_mask": attn, "release_mask": rm})
        attr_probs = 1.0 / (1.0 + np.exp(-attr_logits))
        tok_preds = tok_logits.argmax(axis=-1)

        for i, c in enumerate(chunk):
            src = c["source"]
            pred_attrs = {attr_labels[j] for j, p in enumerate(attr_probs[i]) if p >= attr_tau}
            gold_attrs = set(c["attrs"])
            tp = len(pred_attrs & gold_attrs)
            fp = len(pred_attrs - gold_attrs)
            fn = len(gold_attrs - pred_attrs)
            if fp or fn:
                attr_misses.append((src, c["release"][:90], sorted(gold_attrs - pred_attrs), sorted(pred_attrs - gold_attrs)))

            pred_rip = decode_ripper(c["release"], tok_preds[i].tolist(), encs[i].offsets, rm[i].tolist())
            gold_rip = c["ripper"]
            rip_match = (pred_rip or "").lower() == (gold_rip or "").lower()
            if not rip_match:
                rip_misses.append((src, gold_rip, pred_rip, c["release"][:100]))

            for bucket in ("all", src):
                st = stats[bucket]
                st["tp"] += tp
                st["fp"] += fp
                st["fn"] += fn
                st["rip_tot"] += 1
                st["rip_ok"] += int(rip_match)
                if gold_rip:
                    st["rip_pos_tot"] += 1
                    st["rip_pos_ok"] += int(rip_match)
                else:
                    st["rip_neg_tot"] += 1
                    st["rip_neg_ok"] += int(rip_match)

    dt = time.perf_counter() - t0
    print(f"Evaluated {len(cases)} cases in {dt:.2f}s ({1000*dt/len(cases):.1f} ms/entry on 4 CPU threads)")
    for k, st in stats.items():
        p = 100.0 * st["tp"] / (st["tp"] + st["fp"]) if (st["tp"] + st["fp"]) else 100.0
        r = 100.0 * st["tp"] / (st["tp"] + st["fn"]) if (st["tp"] + st["fn"]) else 100.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        ra = 100.0 * st["rip_ok"] / st["rip_tot"]
        rpos = 100.0 * st["rip_pos_ok"] / st["rip_pos_tot"] if st["rip_pos_tot"] else 100.0
        rneg = 100.0 * st["rip_neg_ok"] / st["rip_neg_tot"] if st["rip_neg_tot"] else 100.0
        print(f"  {k:22s} | attr F1={f1:5.2f}% (P={p:5.2f}% R={r:5.2f}%) | ripper exact={ra:5.2f}% (pos={rpos:5.2f}% [{st['rip_pos_ok']}/{st['rip_pos_tot']}], neg={rneg:5.2f}% [{st['rip_neg_ok']}/{st['rip_neg_tot']}])")

    print(f"\nSample ripper misses ({len(rip_misses)} total):")
    for m in rip_misses[:15]:
        print(" ", m)
    print(f"\nSample attr misses ({len(attr_misses)} total):")
    for m in attr_misses[:12]:
        print(" ", m)


if __name__ == "__main__":
    main()

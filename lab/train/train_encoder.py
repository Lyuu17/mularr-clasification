"""Track A: Zero-shot baseline export OR bf16 GPU fine-tuning + dynamic INT8 ONNX export
for multilingual cross-encoders (mDeBERTa-v3 / bge-reranker-v2-m3).

usage:
  # Zero-shot ONNX export (no training):
  python train_encoder.py --base MoritzLaurer/mDeBERTa-v3-base-mnli-xnli --out models/mdeberta-zs --zero-shot
  # Fine-tuned + INT8 ONNX export on AMD RX 7900 XT (ROCm bf16):
  python train_encoder.py --base MoritzLaurer/mDeBERTa-v3-base-mnli-xnli --out models/mdeberta-ft --epochs 4 --lr 2e-5
  python train_encoder.py --base BAAI/bge-reranker-v2-m3 --out models/bge-m3-ft --epochs 3 --lr 1.5e-5 --batch-size 16
"""
import argparse
import gc
import json
import pathlib
import sys
import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

HERE = pathlib.Path(__file__).resolve().parent
LAB_DIR = HERE.parent
ROOT = LAB_DIR.parent
DATA_DIR = ROOT / "local_data" / "train_data"
sys.path.insert(0, str(LAB_DIR))
import bench  # noqa: E402


def load_jsonl(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


class PairDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=160):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        return bench.format_encoder_query(r["q"]), r["release"], 1.0 if r["same_title"] else 0.0


def make_collate(tokenizer, max_length):
    def collate(batch):
        qs = [b[0] for b in batch]
        rs = [b[1] for b in batch]
        ys = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        enc = tokenizer(qs, rs, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc["labels"] = ys
        return enc
    return collate


def extract_pos_prob(logits, num_labels, entailment_idx=0, contradiction_idx=2):
    if num_labels == 1:
        return torch.sigmoid(logits.squeeze(-1))
    if num_labels == 2:
        return torch.softmax(logits, dim=-1)[:, 1]
    pair = logits[:, [contradiction_idx, entailment_idx]]
    return torch.softmax(pair, dim=-1)[:, 1]


def calibrate_threshold(probs, labels, target_precision=0.99):
    """Pick threshold maximizing F1 subject to precision >= target_precision, choosing a safe margin on ties."""
    probs = np.asarray(probs)
    labels = np.asarray(labels).astype(int)
    candidates = []
    fallback_t, fallback_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.98, 187):
        pred = (probs >= t).astype(int)
        tp = int(((pred == 1) & (labels == 1)).sum())
        fp = int(((pred == 1) & (labels == 0)).sum())
        fn = int(((pred == 0) & (labels == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        if f1 > fallback_f1:
            fallback_f1, fallback_t = f1, float(t)
        if prec >= target_precision:
            candidates.append((f1, prec, rec, float(t)))
    if not candidates:
        return round(fallback_t, 3), round(fallback_f1, 4), 0.0, 0.0
    max_f1 = max(c[0] for c in candidates)
    tied = [c for c in candidates if c[0] >= max_f1 - 1e-4]
    # Pick 65th-percentile threshold in the optimal plateau for stronger FP margin
    chosen = tied[int(0.65 * (len(tied) - 1))]
    return round(chosen[3], 3), round(chosen[0], 4), round(chosen[1], 4), round(chosen[2], 4)


@torch.no_grad()
def eval_probs(model, loader, device, num_labels, entailment_idx=0, contradiction_idx=2, use_bf16=False):
    model.eval()
    probs, labels = [], []
    for batch in loader:
        y = batch.pop("labels").numpy().tolist()
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(**batch)
        p = extract_pos_prob(out.logits.float(), num_labels, entailment_idx, contradiction_idx).cpu().numpy().tolist()
        probs.extend(p)
        labels.extend(y)
    return probs, labels


class OnnxLogitWrapper(torch.nn.Module):
    def __init__(self, model, accept_token_type):
        super().__init__()
        self.model = model
        self.accept_token_type = accept_token_type

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        if self.accept_token_type and token_type_ids is not None:
            return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export_onnx_int8(model, tokenizer, out_dir, max_length=160, quantize=True):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").float().eval()
    sample = tokenizer("movie: Dune (2024)", "Dune (2024) 1080p.mkv", return_tensors="pt", max_length=max_length, truncation=True)
    has_tt = "token_type_ids" in sample and "token_type_ids" in model_cpu.forward.__code__.co_varnames
    wrapper = OnnxLogitWrapper(model_cpu, has_tt).eval()

    fp32_path = out_dir / "model.onnx"
    if has_tt:
        inputs = (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"])
        in_names = ["input_ids", "attention_mask", "token_type_ids"]
        dyn = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "token_type_ids": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        }
    else:
        inputs = (sample["input_ids"], sample["attention_mask"])
        in_names = ["input_ids", "attention_mask"]
        dyn = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        }

    torch.onnx.export(
        wrapper,
        inputs,
        str(fp32_path),
        input_names=in_names,
        output_names=["logits"],
        dynamic_axes=dyn,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    tokenizer.save_pretrained(str(out_dir))
    del wrapper, model_cpu, sample
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if quantize:
        q_path = out_dir / "model_int8.onnx"
        quantize_dynamic(
            str(fp32_path),
            str(q_path),
            weight_type=QuantType.QUInt8,
        )
        # Remove bulky fp32 weights to save disk (keep int8)
        fp32_path.unlink(missing_ok=True)
        for ext_data in out_dir.glob("model.onnx*"):
            if ext_data.name != "model_int8.onnx":
                ext_data.unlink(missing_ok=True)
        print(f"Exported quantized INT8 ONNX to {q_path} ({q_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    else:
        print(f"Exported FP32 ONNX to {fp32_path} ({fp32_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--zero-shot", action="store_true")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-length", type=int, default=160)
    p.add_argument("--fp-weight", type=float, default=1.35, help="Extra weight on negative examples to minimize FPs")
    p.add_argument("--target-precision", type=float, default=0.99)
    p.add_argument("--no-quant", action="store_true")
    p.add_argument("--fp32", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # DeBERTa-v3 disentangled attention overflows in bf16/fp16 autocast; use fp32 for DeBERTa.
    use_bf16 = (device.type == "cuda") and (not args.fp32) and ("deberta" not in args.base.lower())
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}), bf16={use_bf16}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")
    val_loader = DataLoader(PairDataset(val_rows, tokenizer, args.max_length), batch_size=64, shuffle=False, collate_fn=make_collate(tokenizer, args.max_length))

    if args.zero_shot:
        model = AutoModelForSequenceClassification.from_pretrained(args.base, use_kernels=False, dtype=torch.float32).to(device)
        num_labels = model.config.num_labels
        ent_idx, con_idx = 0, 2
        if hasattr(model.config, "label2id") and model.config.label2id:
            l2i = {k.lower(): v for k, v in model.config.label2id.items()}
            if "entailment" in l2i:
                ent_idx = l2i["entailment"]
            if "contradiction" in l2i:
                con_idx = l2i["contradiction"]
        probs, labels = eval_probs(model, val_loader, device, num_labels, ent_idx, con_idx, use_bf16=use_bf16)
        tau, f1, prec, rec = calibrate_threshold(probs, labels, args.target_precision)
        print(f"Zero-shot val calibration: threshold={tau}, f1={f1}, prec={prec}, rec={rec}", flush=True)
        out_dir = ROOT / args.out
        export_onnx_int8(model, tokenizer, out_dir, args.max_length, quantize=not args.no_quant)
        meta = {
            "base": args.base, "zero_shot": True, "threshold": tau,
            "num_labels": num_labels, "entailment_idx": ent_idx, "contradiction_idx": con_idx,
            "max_length": args.max_length, "val_f1": f1, "val_prec": prec, "val_rec": rec,
        }
        (out_dir / "classifier_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return

    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    train_loader = DataLoader(
        PairDataset(train_rows, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_collate(tokenizer, args.max_length),
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=1, ignore_mismatched_sizes=True, use_kernels=False, dtype=torch.float32
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.08 * total_steps), total_steps)
    # pos_weight < 1 penalizes false positives relatively more than false negatives
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0 / args.fp_weight], device=device))

    best_state, best_f1, best_tau, best_stats = None, -1.0, 0.5, (0.0, 0.0)
    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            y = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(**batch).logits.squeeze(-1)
                loss = loss_fn(logits, y)
            if torch.isnan(loss):
                raise RuntimeError("NaN loss encountered; retry with --fp32 or lower --lr")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        probs, labels = eval_probs(model, val_loader, device, 1, use_bf16=use_bf16)
        tau, f1, prec, rec = calibrate_threshold(probs, labels, args.target_precision)
        print(f"Epoch {epoch}/{args.epochs} loss={total_loss/len(train_loader):.4f} val_f1={f1} prec={prec} rec={rec} tau={tau} ({time.perf_counter()-t_start:.1f}s)", flush=True)
        if f1 >= best_f1:
            best_f1, best_tau, best_stats = f1, tau, (prec, rec)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    del optimizer, scheduler, best_state, train_loader, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    out_dir = ROOT / args.out
    meta = {
        "base": args.base, "zero_shot": False, "threshold": best_tau,
        "num_labels": 1, "max_length": args.max_length,
        "val_f1": best_f1, "val_prec": best_stats[0], "val_rec": best_stats[1],
        "train_seconds": round(time.perf_counter() - t_start, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "classifier_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    export_onnx_int8(model, tokenizer, out_dir, args.max_length, quantize=not args.no_quant)
    print(f"Saved best model & metadata to {out_dir}", flush=True)


if __name__ == "__main__":
    main()

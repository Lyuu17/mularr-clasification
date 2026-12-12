"""Multi-task bf16 GPU fine-tuning + dynamic INT8 ONNX export for jhu-clsp/mmBERT-base.

Single forward pass outputs 3 heads:
  1. logits       [B, 1]      -> same_title match probability (Head 1)
  2. attr_logits  [B, K]      -> 51 release attributes: video/HDR/10bit/audio/edition/flags/service/tracker (Head 2)
  3. token_logits [B, L, 3]   -> BIO token tagger (O, B-RIPPER, I-RIPPER) for open-vocabulary ripper extraction (Head 3)
"""
import argparse
import gc
import json
import pathlib
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

HERE = pathlib.Path(__file__).resolve().parent
TITLES_DIR = HERE.parent
DATA_DIR = TITLES_DIR / "local_data" / "train_data"
sys.path.insert(0, str(TITLES_DIR))
sys.path.insert(0, str(HERE))

import bench  # noqa: E402
import meta_labels as ml  # noqa: E402
from train_encoder import calibrate_threshold  # noqa: E402


def load_jsonl(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


class MultiTaskDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        q_str = bench.format_encoder_query(r["q"])
        rel = r["release"]
        y_match = 1.0 if r.get("same_title") else 0.0
        has_match = 1.0 if r.get("has_match_label", True) else 0.0
        attr_set = set(r.get("attrs") or [])
        y_attr = [1.0 if a in attr_set else 0.0 for a in ml.ATTR_LABELS]
        rspan = r.get("ripper_span")
        return q_str, rel, y_match, has_match, y_attr, rspan, r.get("ripper")


def make_collate(tokenizer, max_length):
    eos_id = int(tokenizer.eos_token_id)

    def collate(batch):
        qs = [b[0] for b in batch]
        rs = [b[1] for b in batch]
        y_match = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        has_match = torch.tensor([b[3] for b in batch], dtype=torch.float32)
        y_attr = torch.tensor([b[4] for b in batch], dtype=torch.float32)
        rspans = [b[5] for b in batch]
        rippers = [b[6] for b in batch]

        enc = tokenizer(
            qs,
            rs,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        ids = enc["input_ids"]
        attn = enc["attention_mask"]
        offsets = enc.pop("offset_mapping")  # [B, L, 2]
        bsz, seqlen = ids.shape

        release_mask = torch.zeros((bsz, seqlen), dtype=torch.float32)
        bio_labels = torch.full((bsz, seqlen), -100, dtype=torch.long)

        for i in range(bsz):
            row_ids = ids[i].tolist()
            row_attn = attn[i].tolist()
            # Locate first <eos> separating query and release
            eos_positions = [idx for idx, tid in enumerate(row_ids) if tid == eos_id and row_attn[idx] == 1]
            if not eos_positions:
                continue
            rel_start = eos_positions[0] + 1
            rel_end = eos_positions[1] if len(eos_positions) >= 2 else sum(row_attn)
            if rel_start >= rel_end:
                continue

            rspan = rspans[i]
            started_rip = False
            for t in range(rel_start, rel_end):
                release_mask[i, t] = 1.0
                bio_labels[i, t] = 0
                if rspan is not None:
                    ts, te = int(offsets[i, t, 0]), int(offsets[i, t, 1])
                    if te > ts and te > rspan[0] and ts < rspan[1]:
                        bio_labels[i, t] = 1 if not started_rip else 2
                        started_rip = True

        enc["release_mask"] = release_mask
        enc["y_match"] = y_match
        enc["has_match"] = has_match
        enc["y_attr"] = y_attr
        enc["bio_labels"] = bio_labels
        enc["_offsets"] = offsets
        enc["_releases"] = rs
        enc["_rippers"] = rippers
        return enc

    return collate


class MultiTaskTitleModel(nn.Module):
    def __init__(self, base_name: str, num_attrs: int):
        super().__init__()
        base_cls = AutoModelForSequenceClassification.from_pretrained(
            base_name, num_labels=1, ignore_mismatched_sizes=True, use_kernels=False, dtype=torch.float32, local_files_only=True
        )
        self.config = base_cls.config
        self.pooling = getattr(self.config, "classifier_pooling", "mean")
        self.encoder = base_cls.model
        self.match_head = base_cls.head
        self.match_drop = base_cls.drop
        self.match_classifier = base_cls.classifier

        hdim = self.config.hidden_size
        self.attr_head = nn.Sequential(
            nn.Linear(hdim, hdim),
            nn.GELU(),
            nn.LayerNorm(hdim),
            nn.Dropout(0.1),
            nn.Linear(hdim, num_attrs),
        )
        self.token_head = nn.Sequential(
            nn.LayerNorm(hdim),
            nn.Dropout(0.1),
            nn.Linear(hdim, len(ml.BIO_LABELS)),
        )

    def forward(self, input_ids, attention_mask, release_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask)[0]  # [B, L, H]

        # Head 1: exact ModernBERT pooling + match head
        if self.pooling == "cls":
            match_pooled = h[:, 0]
        else:
            am = attention_mask.to(h.dtype).unsqueeze(-1)
            match_pooled = (h * am).sum(dim=1) / am.sum(dim=1).clamp(min=1e-6)
        logits = self.match_classifier(self.match_drop(self.match_head(match_pooled)))  # [B, 1]

        # Head 2: release-only pooled attributes
        rm = release_mask.to(h.dtype).unsqueeze(-1)
        rel_pooled = (h * rm).sum(dim=1) / rm.sum(dim=1).clamp(min=1e-6)
        attr_logits = self.attr_head(rel_pooled)  # [B, K]

        # Head 3: token-level BIO ripper tagger
        token_logits = self.token_head(h)  # [B, L, 3]
        return logits, attr_logits, token_logits


def decode_ripper_from_bio(release: str, pred_tags: list[int], offsets: list[tuple[int, int]], rel_mask: list[float]) -> str | None:
    """Decode best BIO ripper span from release tokens back into exact raw substring."""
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
    s, e = best_span
    raw = release[s:e].strip(" ._-[](){}")
    return raw if len(raw) >= 2 else None


@torch.no_grad()
def evaluate(model, loader, device, use_bf16=False, target_precision=0.99):
    model.eval()
    m_probs, m_labels = [], []
    attr_tp = attr_fp = attr_fn = 0
    rip_ok = rip_tot = 0

    for batch in loader:
        offsets = batch.pop("_offsets").numpy()
        releases = batch.pop("_releases")
        gold_rippers = batch.pop("_rippers")
        y_match = batch.pop("y_match").numpy()
        has_match = batch.pop("has_match").numpy()
        y_attr = batch.pop("y_attr").numpy()
        _ = batch.pop("bio_labels")
        rel_mask_np = batch["release_mask"].numpy()

        in_batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, attr_logits, token_logits = model(**in_batch)

        probs = torch.sigmoid(logits.float().squeeze(-1)).cpu().numpy()
        for p, y, hm in zip(probs, y_match, has_match):
            if hm > 0.5:
                m_probs.append(float(p))
                m_labels.append(float(y))

        a_pred = (torch.sigmoid(attr_logits.float()).cpu().numpy() >= 0.5).astype(int)
        a_gold = y_attr.astype(int)
        attr_tp += int(((a_pred == 1) & (a_gold == 1)).sum())
        attr_fp += int(((a_pred == 1) & (a_gold == 0)).sum())
        attr_fn += int(((a_pred == 0) & (a_gold == 1)).sum())

        t_pred = token_logits.float().argmax(dim=-1).cpu().numpy()
        for i in range(len(releases)):
            pred_rip = decode_ripper_from_bio(releases[i], t_pred[i].tolist(), offsets[i].tolist(), rel_mask_np[i].tolist())
            gold_rip = gold_rippers[i]
            rip_tot += 1
            if (pred_rip or "").lower() == (gold_rip or "").lower():
                rip_ok += 1

    tau, m_f1, m_prec, m_rec = calibrate_threshold(m_probs, m_labels, target_precision)
    a_prec = attr_tp / (attr_tp + attr_fp) if (attr_tp + attr_fp) else 1.0
    a_rec = attr_tp / (attr_tp + attr_fn) if (attr_tp + attr_fn) else 1.0
    a_f1 = 2 * a_prec * a_rec / (a_prec + a_rec) if (a_prec + a_rec) else 0.0
    rip_acc = rip_ok / rip_tot if rip_tot else 1.0
    return {
        "tau": tau,
        "match_f1": m_f1,
        "match_prec": m_prec,
        "match_rec": m_rec,
        "attr_f1": round(a_f1, 4),
        "attr_prec": round(a_prec, 4),
        "attr_rec": round(a_rec, 4),
        "rip_exact": round(rip_acc, 4),
    }


def export_onnx_int8(model, tokenizer, out_dir, max_length=160, quantize=True):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").float().eval()

    # CRITICAL: trace with a PADDED batch_size=2 input (one long, one short) so
    # ModernBERT's attention_mask padding branch is traced properly for all batch sizes!
    sample = tokenizer(
        ["movie: Deadpool 2 (2018)", "movie: Short (2020)"],
        ["Deadpool.2.2018.UNRATED.720p.BluRay.x264-HD4ME.mkv", "Short.mkv"],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    ids = sample["input_ids"]
    attn = sample["attention_mask"]
    eos_id = int(tokenizer.eos_token_id)
    rm = torch.zeros_like(attn, dtype=torch.float32)
    for row_i in range(ids.shape[0]):
        eos_pos = [i for i, tid in enumerate(ids[row_i].tolist()) if tid == eos_id and attn[row_i, i].item() == 1]
        if len(eos_pos) >= 2:
            rm[row_i, eos_pos[0] + 1 : eos_pos[1]] = 1.0

    with torch.no_grad():
        pt_lg, pt_al, pt_tl = model_cpu(ids, attn, rm)
        pt_lg, pt_al, pt_tl = pt_lg.numpy(), pt_al.numpy(), pt_tl.numpy()

    fp32_path = out_dir / "model.onnx"
    torch.onnx.export(
        model_cpu,
        (ids, attn, rm),
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "release_mask"],
        output_names=["logits", "attr_logits", "token_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "release_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
            "attr_logits": {0: "batch"},
            "token_logits": {0: "batch", 1: "seq"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    tokenizer.save_pretrained(str(out_dir))
    del model_cpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if quantize:
        # Quantize the 256k token embedding Gather table to QUInt8 (~197 MB) while storing
        # transformer MatMul weights as FP16 + Cast(FLOAT) (~220 MB). This avoids ModernBERT
        # GeGLU INT8 activation clipping (cos sim 0.9999 vs 0.885) at ~418 MB on disk!
        g8_path = out_dir / "model_g8_tmp.onnx"
        quantize_dynamic(
            str(fp32_path),
            str(g8_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["Gather"],
        )
        m = onnx.load(str(g8_path))
        cast_nodes = []
        for t in list(m.graph.initializer):
            if t.data_type == TensorProto.FLOAT and len(t.dims) >= 2 and int(np.prod(t.dims)) >= 4096:
                arr16 = numpy_helper.to_array(t).astype(np.float16)
                f16_name = t.name + "_f16"
                m.graph.initializer.remove(t)
                m.graph.initializer.append(numpy_helper.from_array(arr16, name=f16_name))
                cast_nodes.append(helper.make_node("Cast", inputs=[f16_name], outputs=[t.name], to=TensorProto.FLOAT))
        for cn in reversed(cast_nodes):
            m.graph.node.insert(0, cn)
        q_path = out_dir / "model_int8.onnx"
        onnx.save(m, str(q_path))
        del m
        fp32_path.unlink(missing_ok=True)
        g8_path.unlink(missing_ok=True)
        for ext_data in out_dir.glob("model*.onnx*"):
            if ext_data.name != "model_int8.onnx":
                ext_data.unlink(missing_ok=True)
        print(f"Exported Gather-U8 + FP16-weight multi-task ONNX to {q_path} ({q_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        check_path = q_path
    else:
        print(f"Exported FP32 multi-task ONNX to {fp32_path} ({fp32_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        check_path = fp32_path

    # Verify ONNX parity vs PyTorch immediately after export
    import onnxruntime as ort
    sess = ort.InferenceSession(str(check_path), providers=["CPUExecutionProvider"])
    ox_lg, ox_al, ox_tl = sess.run(
        None,
        {
            "input_ids": ids.numpy().astype(np.int64),
            "attention_mask": attn.numpy().astype(np.int64),
            "release_mask": rm.numpy().astype(np.float32),
        },
    )
    print(
        f"ONNX parity check vs PyTorch: match_diff={np.abs(pt_lg - ox_lg).max():.4f}, "
        f"attr_diff={np.abs(pt_al - ox_al).max():.4f}, tok_diff={np.abs(pt_tl - ox_tl).max():.4f}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="jhu-clsp/mmBERT-base")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.8e-5)
    p.add_argument("--head-lr", type=float, default=1.5e-4)
    p.add_argument("--max-length", type=int, default=160)
    p.add_argument("--fp-weight", type=float, default=1.65)
    p.add_argument("--attr-loss-w", type=float, default=0.55)
    p.add_argument("--token-loss-w", type=float, default=0.45)
    p.add_argument("--target-precision", type=float, default=0.99)
    p.add_argument("--no-quant", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}), bf16={use_bf16}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    train_rows = load_jsonl(DATA_DIR / "train_mt.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val_mt.jsonl")
    collate = make_collate(tokenizer, args.max_length)
    train_loader = DataLoader(MultiTaskDataset(train_rows), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(MultiTaskDataset(val_rows), batch_size=64, shuffle=False, collate_fn=collate)

    model = MultiTaskTitleModel(args.base, num_attrs=len(ml.ATTR_LABELS)).to(device)

    # Higher LR for fresh attr_head + token_head so they converge fast alongside the backbone
    backbone_params = list(model.encoder.parameters()) + list(model.match_head.parameters()) + list(model.match_classifier.parameters())
    new_head_params = list(model.attr_head.parameters()) + list(model.token_head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": new_head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )
    total_steps = len(train_loader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.08 * total_steps), total_steps)

    match_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0 / args.fp_weight], device=device), reduction="none")
    attr_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.full((len(ml.ATTR_LABELS),), 2.0, device=device))
    token_loss_fn = nn.CrossEntropyLoss(ignore_index=-100, weight=torch.tensor([1.0, 4.0, 3.0], device=device))

    best_score, best_state, best_metrics = -1.0, None, {}
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_l = tot_m = tot_a = tot_t = 0.0
        for batch in train_loader:
            batch.pop("_offsets")
            batch.pop("_releases")
            batch.pop("_rippers")
            y_match = batch.pop("y_match").to(device)
            has_match = batch.pop("has_match").to(device)
            y_attr = batch.pop("y_attr").to(device)
            bio_labels = batch.pop("bio_labels").to(device)
            in_batch = {k: v.to(device) for k, v in batch.items()}

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, attr_logits, token_logits = model(**in_batch)
                m_raw = match_loss_fn(logits.squeeze(-1), y_match) * has_match
                denom = has_match.sum().clamp(min=1.0)
                l_match = m_raw.sum() / denom if has_match.sum() > 0 else m_raw.sum() * 0.0
                l_attr = attr_loss_fn(attr_logits, y_attr)
                l_tok = token_loss_fn(token_logits.view(-1, len(ml.BIO_LABELS)), bio_labels.view(-1))
                loss = l_match + args.attr_loss_w * l_attr + args.token_loss_w * l_tok

            if torch.isnan(loss):
                raise RuntimeError("NaN loss encountered")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            tot_l += loss.item()
            tot_m += l_match.item()
            tot_a += l_attr.item()
            tot_t += l_tok.item()

        metrics = evaluate(model, val_loader, device, use_bf16=use_bf16, target_precision=args.target_precision)
        n_b = len(train_loader)
        comp = metrics["match_f1"] + 0.15 * metrics["attr_f1"] + 0.15 * metrics["rip_exact"]
        print(
            f"Epoch {epoch}/{args.epochs} loss={tot_l/n_b:.4f} (m={tot_m/n_b:.4f} a={tot_a/n_b:.4f} t={tot_t/n_b:.4f}) "
            f"match_f1={metrics['match_f1']} tau={metrics['tau']} attr_f1={metrics['attr_f1']} rip_exact={metrics['rip_exact']} "
            f"({time.perf_counter()-t_start:.1f}s)",
            flush=True,
        )
        if comp >= best_score:
            best_score = comp
            best_metrics = metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    del optimizer, scheduler, best_state, train_loader, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_dir = TITLES_DIR / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "base": args.base,
        "multitask": True,
        "zero_shot": False,
        "threshold": best_metrics.get("tau", 0.55),
        "attr_threshold": 0.5,
        "num_labels": 1,
        "max_length": args.max_length,
        "eos_token_id": int(tokenizer.eos_token_id),
        "attr_labels": ml.ATTR_LABELS,
        "bio_labels": ml.BIO_LABELS,
        **best_metrics,
        "train_seconds": round(time.perf_counter() - t_start, 1),
    }
    (out_dir / "classifier_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    export_onnx_int8(model, tokenizer, out_dir, args.max_length, quantize=not args.no_quant)
    print(f"Saved best multi-task model & metadata to {out_dir}", flush=True)


if __name__ == "__main__":
    main()

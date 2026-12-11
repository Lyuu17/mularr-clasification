"""Automated >= 1,000-entry zero-leakage evaluation & SLO gate for parse.py + winning ONNX classifier."""
import json
import pathlib
import re
import sys
import time
import unicodedata
import psutil
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
TITLES_DIR = ROOT / "lab"
PROXY_DIR = ROOT / "src"
MODELS_DIR = ROOT / "models"
sys.path.insert(0, str(TITLES_DIR))
sys.path.insert(0, str(PROXY_DIR))

import bench  # noqa: E402
import classifier as clf_mod  # noqa: E402
import parse  # noqa: E402


def _norm(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFD", s or "") if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


@pytest.fixture(scope="module")
def eval_1000():
    p = TITLES_DIR / "eval_1000.json"
    assert p.exists(), "eval_1000.json missing; run python lab/titles/build_eval_1000.py"
    return json.loads(p.read_text(encoding="utf-8"))


def test_eval_1000_size_and_uniqueness(eval_1000):
    assert len(eval_1000) >= 1000, f"Expected >= 1000 entries, got {len(eval_1000)}"
    keys = {(json.dumps(c["q"], sort_keys=True), c["release"]) for c in eval_1000}
    assert len(keys) == len(eval_1000), "Duplicate (q, release) entries found in eval_1000.json"


def test_eval_1000_zero_leakage_vs_train(eval_1000):
    train_path = TITLES_DIR / "local_data" / "train_data" / "train.jsonl"
    if not train_path.exists():
        pytest.skip("train.jsonl not present locally")
    eval_titles = set()
    for c in eval_1000:
        eval_titles.add(_norm(c["q"]["title"]))
        for a in c["q"].get("aka") or []:
            eval_titles.add(_norm(a))
    train_titles = set()
    for line in train_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)["q"]
        train_titles.add(_norm(q["title"]))
        for a in q.get("aka") or []:
            train_titles.add(_norm(a))
    overlap = eval_titles & train_titles
    assert not overlap, f"Train/eval title leakage detected: {sorted(overlap)[:10]}"


def test_eval_1000_parse_exact(eval_1000):
    for c in eval_1000:
        got = parse.parse(c["release"], c["q"]["type"] == "series", include_language=True)
        for field in ("season", "episode", "resolution", "fake", "language"):
            assert got[field] == c["exp"][field], f"{c['release']} [{field}]: {got[field]} != {c['exp'][field]}"


def test_eval_1000_winning_onnx_slo_gate(eval_1000):
    model_dir = next(
        (MODELS_DIR / n for n in ("mmbert-ft-v6", "mmbert-ft-v5", "mmbert-ft-v4")
         if (MODELS_DIR / n / "model_int8.onnx").exists()),
        None,
    )
    if model_dir is None:
        pytest.skip("No trained mmbert ONNX model present locally")

    clf = clf_mod.OnnxTitleClassifier(model_dir, threads=4, threshold=0.55)
    t0 = time.perf_counter()
    tp = fp = tn = fn = 0
    to_score = []
    for idx, c in enumerate(eval_1000):
        q, rel = c["q"], c["release"]
        exp_dec = bench.decision(q, c["exp"])
        p = parse.parse(rel, q["type"] == "series", include_language=True)
        rej, _ = parse.fast_reject(q, p, rel)
        if rej:
            if not exp_dec:
                tn += 1
            else:
                fn += 1
        else:
            to_score.append((q, rel, p, exp_dec))

    probs = clf.score_many([(clf_mod.format_query(q), rel) for q, rel, _, _ in to_score], batch_size=16)
    for (q, rel, p, exp_dec), prob in zip(to_score, probs):
        pred_dec = bench.decision(q, {"same_title": prob >= clf.threshold, **p})
        if pred_dec and exp_dec:
            tp += 1
        elif pred_dec and not exp_dec:
            fp += 1
        elif not pred_dec and not exp_dec:
            tn += 1
        else:
            fn += 1

    dt = time.perf_counter() - t0
    n = len(eval_1000)
    decision_pct = 100.0 * (tp + tn) / n
    precision_pct = 100.0 * tp / (tp + fp) if (tp + fp) else 100.0
    recall_pct = 100.0 * tp / (tp + fn) if (tp + fn) else 100.0
    ms_avg = 1000.0 * dt / n
    mi = psutil.Process().memory_info()
    peak_mb = (getattr(mi, "peak_wset", None) or mi.rss) / (1024 * 1024)

    assert decision_pct >= 99.0, f"decision {decision_pct:.2f}% < 99.0% (tp={tp}, fp={fp}, tn={tn}, fn={fn})"
    assert precision_pct >= 99.0, f"precision {precision_pct:.2f}% < 99.0% (fp={fp})"
    assert recall_pct >= 98.5, f"recall {recall_pct:.2f}% < 98.5% (fn={fn})"
    assert ms_avg <= 45.0, f"latency {ms_avg:.1f} ms/entry > 45.0 ms"
    assert peak_mb <= 1200.0, f"peak RSS {peak_mb:.1f} MB > 1200 MB (hard cap 4096 MB)"

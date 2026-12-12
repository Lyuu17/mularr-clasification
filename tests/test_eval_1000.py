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

    live_path = TITLES_DIR / "eval_torznab_live.json"
    if live_path.exists():
        live_titles = set()
        for c in json.loads(live_path.read_text(encoding="utf-8")):
            live_titles.add(_norm(c["q"]["title"]))
        live_overlap = live_titles & train_titles
        assert not live_overlap, f"Train/live-eval leakage detected: {sorted(live_overlap)[:10]}"


def test_eval_1000_parse_exact(eval_1000):
    for c in eval_1000:
        got = parse.parse(c["release"], c["q"]["type"] == "series", include_language=True)
        for field in ("season", "episode", "resolution", "fake", "language"):
            assert got[field] == c["exp"][field], f"{c['release']} [{field}]: {got[field]} != {c['exp'][field]}"


def test_eval_1000_winning_onnx_slo_gate(eval_1000):
    model_dir = next(
        (MODELS_DIR / n for n in ("mmbert-mt-v15", "mmbert-ft-v12", "mmbert-ft-v8", "mmbert-ft-v6")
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
    assert ms_avg <= 60.0, f"latency {ms_avg:.1f} ms/entry > 60.0 ms"
    assert peak_mb <= 1400.0, f"peak RSS {peak_mb:.1f} MB > 1400 MB (hard cap 4096 MB)"


def test_eval_torznab_live_raw_prefix_invariance_slo_gate():
    """Verify mmbert-mt-v15 (or v12/v8) passes >=98.5% on 934 unseen live Radarr+Sonarr Torznab items with ZERO prefix stripping."""
    live_path = TITLES_DIR / "eval_torznab_live.json"
    if not live_path.exists():
        pytest.skip("eval_torznab_live.json not present")
    model_dir = next(
        (MODELS_DIR / n for n in ("mmbert-mt-v15", "mmbert-ft-v12", "mmbert-ft-v8")
         if (MODELS_DIR / n / "model_int8.onnx").exists()),
        None,
    )
    if model_dir is None:
        pytest.skip("No live-tuned mmbert ONNX model present locally")

    cases = json.loads(live_path.read_text(encoding="utf-8"))
    clf = clf_mod.OnnxTitleClassifier(model_dir, threads=4, threshold=0.55)

    # Confirm raw prefix invariance (NO stripping!) on real live Mularr examples
    raw_pairs = [
        (
            clf_mod.format_query({"type": "movie", "title": "I Am Legend", "year": 2007, "aka": ["Soy leyenda"]}),
            "[kad emule-qt.org] Soy leyenda (2007) [(Final Cinematografico) m1080p h264 AC3 5.1 Spa Eng Fre +Sub].mkv",
        ),
        (
            clf_mod.format_query({"type": "movie", "title": "BlacKkKlansman", "year": 2018, "aka": ["Infiltrado del KKKlan"]}),
            "[kad emule-qt.org] BlacKkKlansman.2018.1080p.BluRay.x264-GECKOS.mkv",
        ),
        (
            clf_mod.format_query({"type": "series", "title": "Loki", "year": 2021, "aka": []}),
            "Marvel's.Loki.1x01.Glorious.Purpose.720p.WEBRip.x264.[tvu.org.ru].mkv",
        ),
        (
            clf_mod.format_query({"type": "movie", "title": "Blade Runner", "year": 1982, "aka": []}),
            "blade.runner.1982.the.final.cut.2160p.uhd.bluray.x265-depth.sample.mkv",
        ),
    ]
    p_scores = clf.score_many(raw_pairs, batch_size=8)
    assert p_scores[0] >= 0.90, f"Expected [kad] Soy leyenda >= 0.90, got {p_scores[0]:.4f}"
    assert p_scores[1] >= 0.90, f"Expected [kad] BlacKkKlansman >= 0.90, got {p_scores[1]:.4f}"
    assert p_scores[2] >= 0.80, f"Expected Marvel's Loki >= 0.80, got {p_scores[2]:.4f}"
    assert p_scores[3] < 0.20, f"Expected .sample.mkv < 0.20, got {p_scores[3]:.4f}"

    tp = fp = tn = fn = 0
    to_score = []
    for c in cases:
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

    probs = clf.score_many([(clf_mod.format_query(q), rel) for q, rel, _, _ in to_score], batch_size=8)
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

    n = len(cases)
    decision_pct = 100.0 * (tp + tn) / n
    precision_pct = 100.0 * tp / (tp + fp) if (tp + fp) else 100.0
    recall_pct = 100.0 * tp / (tp + fn) if (tp + fn) else 100.0
    assert decision_pct >= 98.5, f"live Torznab decision {decision_pct:.2f}% < 98.5% (tp={tp}, fp={fp}, tn={tn}, fn={fn})"
    assert precision_pct >= 99.0, f"live Torznab precision {precision_pct:.2f}% < 99.0% (fp={fp})"
    assert recall_pct >= 98.0, f"live Torznab recall {recall_pct:.2f}% < 98.0% (fn={fn})"


def test_eval_metadata_multitask_encoding_and_ripper_slo_gate():
    """Verify multi-task ONNX Head 2 (51 encoding/HDR/audio/edition/service/tracker attrs) & Head 3 (BIO ripper)."""
    meta_path = TITLES_DIR / "eval_metadata.json"
    model_dir = MODELS_DIR / "mmbert-mt-v15"
    if not meta_path.exists() or not (model_dir / "model_int8.onnx").exists():
        pytest.skip("eval_metadata.json or mmbert-mt-v15 not present locally")

    cases = json.loads(meta_path.read_text(encoding="utf-8"))
    clf = clf_mod.OnnxTitleClassifier(model_dir, threads=4, threshold=0.55)
    assert clf.is_multitask, "Expected multi-task ONNX model with attr_logits & token_logits"

    pairs = [(clf_mod.format_query(c["q"]), c["release"]) for c in cases]
    preds = clf.predict_many(pairs, batch_size=16)

    tp = fp = fn = 0
    rip_ok = rip_tot = synth_ok = synth_tot = 0
    for c, pred in zip(cases, preds):
        pa = set(pred["attrs"])
        ga = set(c["attrs"])
        tp += len(pa & ga)
        fp += len(pa - ga)
        fn += len(ga - pa)
        ok = (pred["ripper"] or "").lower() == (c["ripper"] or "").lower()
        rip_tot += 1
        rip_ok += int(ok)
        if c["source"] == "unseen_ripper_synth":
            synth_tot += 1
            synth_ok += int(ok)

    prec = 100.0 * tp / (tp + fp) if (tp + fp) else 100.0
    rec = 100.0 * tp / (tp + fn) if (tp + fn) else 100.0
    attr_f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    rip_pct = 100.0 * rip_ok / rip_tot
    synth_pct = 100.0 * synth_ok / synth_tot if synth_tot else 100.0

    assert attr_f1 >= 97.5, f"multi-task attr F1 {attr_f1:.2f}% < 97.5% (P={prec:.2f}% R={rec:.2f}%)"
    assert rip_pct >= 90.0, f"multi-task ripper exact {rip_pct:.2f}% < 90.0% ({rip_ok}/{rip_tot})"
    assert synth_pct >= 97.0, f"zero-shot unseen ripper exact {synth_pct:.2f}% < 97.0% ({synth_ok}/{synth_tot})"

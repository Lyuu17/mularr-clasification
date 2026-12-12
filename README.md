# mularr-classifier

Lightweight, CPU-only local title classifier and Torznab proxy for **Radarr**, **Sonarr**, and **Mularr** (eD2k / Hispashare / messy Spanish & English P2P filenames).

Combines a hardened deterministic parser ([src/parse.py](src/parse.py)) with a **3-head multi-task fine-tuned `jhu-clsp/mmBERT-base`** multilingual ModernBERT ONNX model (`421 MB` Gather-U8 + FP16-weights) — predicting **`same_title`**, **51 encoding/HDR/audio/edition/service/tracker attributes**, and **open-vocabulary ripper/release-group spans (BIO tagger)** in a **single CPU forward pass** (~970 MB peak RAM, well under a 4 GB cap, zero PyTorch or Ollama daemon required at runtime).

## Key Results

Evaluated on **4 CPU threads** against **2,735+ zero-leakage test cases** (`0%` title/AKA overlap with training, **no regex prefix stripping**):

| Metric | Value |
|---|---|
| **`eval_1000.json`** (n=1,170 zero-leakage benchmark) | **99.8%** decision (`99.8%` prec / `99.8%` rec, `1` FP / `1` FN) |
| **`eval_torznab_live.json`** (n=934 unseen live Radarr+Sonarr Torznab) | **98.8%** decision (`100.0%` prec / `98.4%` rec, `0` FP) |
| **`eval_metadata.json` — Head 2 (51 encoding/HDR/audio/edition/service/tracker attrs, n=603)** | **98.8%** micro F1 (`99.5%` prec / `98.1%` rec) |
| **`eval_metadata.json` — Head 3 (open-vocabulary BIO ripper extraction, n=603)** | **99.5%** zero-shot unseen rippers (`93.7%` overall incl. bare eD2k rippers) |
| **Deterministic parser (`parse.py`)** | **100.0%** exact on season, episode, resolution, fake, language |
| **CPU latency (4 threads)** | **28.1 ms/entry** on `eval_1000.json` (`p50 = 0 ms` via prefilter) |
| **Memory footprint** | **~970 MB peak RSS** (pure `onnxruntime` + `tokenizers`, `mem_limit: 1536m`) |

## Architecture

- **Torznab Proxy ([src/app.py](src/app.py))**: Sits between Radarr/Sonarr and Mularr on port `8945`.
- **Automatic AKA Resolution ([src/arr_lookup.py](src/arr_lookup.py))**: Queries Radarr/Sonarr `/api/v3` (read-only, 15 min cache) to fetch canonical title, year, and Latin-prioritized `alternateTitles`.
- **0-ms Deterministic Prefilter ([src/parse.py](src/parse.py))**: Rejects non-video/eBook/ROM/subtitle/Synology fakes, explicit TV episodes on movie searches, wrong movie years (`|year - wanted| >= 2`), and wrong season/episode numbers before invoking the model.
- **SQLite WAL Decision Cache ([src/cache.py](src/cache.py))**: 30-day cache + `/debug/recent` audit log.
- **Disk Filenames Untouched**: Rewrites *only* the Torznab RSS `<title>` for accepted matches so Radarr/Sonarr parse quality, source, language, and S/E cleanly; original `<link>`, `<enclosure>`, `<guid>`, and downloaded filenames remain unchanged.

## Quick Start (Docker / Dockge)

The prebuilt `ghcr.io/lyuu17/mularr-clasification:latest` image already bundles the `mmbert-mt-v15` multi-task ONNX model (~421 MB, ~970 MB peak RAM):

1. Paste [compose.yaml](compose.yaml) into Dockge (or copy `.env.example` to `.env`) and fill in `MULARR_URL`, `RADARR_URL`, `RADARR_API_KEY`, `SONARR_URL`, `SONARR_API_KEY`.
2. Deploy (`SHADOW_MODE=true` is enabled by default so you can inspect decisions before filtering live):
   ```bash
   docker compose up -d
   ```
3. Check health and RAM usage:
   ```bash
   curl http://localhost:8945/health
   ```
4. Point Radarr/Sonarr's Mularr Torznab indexer port to `8945`, run a few Interactive Searches, and inspect `http://localhost:8945/debug/recent`.
5. Once satisfied, set `SHADOW_MODE=false` and restart the container.

## Running Tests

```bash
pytest tests/ -v
```

Includes 87 automated tests:
- `tests/test_parse.py`: 72 parser, prefilter & multi-task title synthesis regression tests
- `tests/test_proxy.py`: 9 FastAPI Torznab proxy integration tests (live mode, shadow mode, generic `t=search`, real multi-task ONNX model)
- `tests/test_eval_1000.py`: 6 automated zero-leakage & SLO gate tests (`eval_1000.json`, `eval_torznab_live.json` raw prefix invariance, `eval_metadata.json` encoding & BIO ripper extraction)

## Training / Rebuilding the Multi-Task ONNX Model

```bash
# Install training deps (plus PyTorch CUDA or ROCm for your GPU)
pip install -r requirements-train.txt

# 1. Generate zero-leakage base dataset + multi-task metadata/ripper labels
python lab/train/gen_data.py
python lab/train/build_mt_dataset.py

# 2. Fine-tune 3-head jhu-clsp/mmBERT-base and export Gather-U8 + FP16-weight ONNX (~421 MB)
python lab/train/train_multitask.py \
  --base jhu-clsp/mmBERT-base \
  --out models/mmbert-mt-v15 \
  --epochs 3 --batch-size 16 --lr 1.8e-5 --head-lr 3.0e-4 --fp-weight 1.65 --attr-loss-w 0.25 --token-loss-w 0.25

# 3. Benchmark Head 1 (same_title) and Heads 2+3 (encoding & ripper) on 4 CPU threads
python lab/bench.py --onnx models/mmbert-mt-v15 --threshold 0.55 --cases eval_1000.json --prefilter --threads 4 --onnx-batch 8
python lab/eval_multitask.py models/mmbert-mt-v15
```

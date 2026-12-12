# mularr-classifier

Lightweight, CPU-only local title classifier and Torznab proxy for **Radarr**, **Sonarr**, and **Mularr** (eD2k / Hispashare / messy Spanish & English P2P filenames).

Combines a hardened deterministic parser ([src/parse.py](src/parse.py)) with a fine-tuned **`jhu-clsp/mmBERT-base`** multilingual ModernBERT INT8 ONNX classifier (`309 MB`) — running in **~455 MB steady / ~619 MB peak RAM** (well under a 4 GB cap, zero PyTorch or Ollama daemon required at runtime).

## Key Results

Evaluated on **4 CPU threads** against **2,104+ zero-leakage test cases** (`0%` title/AKA overlap with training, **no regex prefix stripping**):

| Metric | Value |
|---|---|
| **`eval_1000.json`** (n=1,170 zero-leakage benchmark) | **99.7%** decision (`100.0%` prec / `99.1%` rec, `0` FP) |
| **`eval_torznab_live.json`** (n=934 unseen live Radarr+Sonarr Torznab) | **99.5%** decision (`100.0%` prec / `99.3%` rec, `0` FP) |
| **Deterministic parser (`parse.py`)** | **100.0%** exact on season, episode, resolution, fake, language |
| **CPU latency (4 threads)** | **11.7 ms/entry** on `eval_1000.json` (`p50 = 0 ms` via prefilter) |
| **Memory footprint** | **~535–607 MB steady / 624 MB peak RSS** (pure `onnxruntime` + `tokenizers`) |

## Architecture

- **Torznab Proxy ([src/app.py](src/app.py))**: Sits between Radarr/Sonarr and Mularr on port `8945`.
- **Automatic AKA Resolution ([src/arr_lookup.py](src/arr_lookup.py))**: Queries Radarr/Sonarr `/api/v3` (read-only, 15 min cache) to fetch canonical title, year, and Latin-prioritized `alternateTitles`.
- **0-ms Deterministic Prefilter ([src/parse.py](src/parse.py))**: Rejects non-video/eBook/ROM/subtitle/Synology fakes, explicit TV episodes on movie searches, wrong movie years (`|year - wanted| >= 2`), and wrong season/episode numbers before invoking the model.
- **SQLite WAL Decision Cache ([src/cache.py](src/cache.py))**: 30-day cache + `/debug/recent` audit log.
- **Disk Filenames Untouched**: Rewrites *only* the Torznab RSS `<title>` for accepted matches so Radarr/Sonarr parse quality, source, language, and S/E cleanly; original `<link>`, `<enclosure>`, `<guid>`, and downloaded filenames remain unchanged.

## Quick Start (Docker / Dockge)

The prebuilt `ghcr.io/lyuu17/mularr-clasification:latest` image already bundles the `mmbert-ft-v12` INT8 ONNX model (~342 MiB compressed, ~600 MB steady RAM):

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

Includes 85 automated tests:
- `tests/test_parse.py`: 71 parser & prefilter unit/regression tests
- `tests/test_proxy.py`: 9 FastAPI Torznab proxy integration tests (live mode, shadow mode, generic `t=search`, real ONNX model)
- `tests/test_eval_1000.py`: 5 automated zero-leakage & SLO gate tests (`eval_1000.json` + `eval_torznab_live.json` raw prefix invariance)

## Training / Rebuilding the INT8 ONNX Model

```bash
# Install training deps (plus PyTorch CUDA or ROCm for your GPU)
pip install -r requirements-train.txt

# 1. Generate zero-leakage synthetic + hard-negative dataset
python lab/train/gen_data.py

# 2. Fine-tune jhu-clsp/mmBERT-base and export dynamic INT8 ONNX (~309 MB)
python lab/train/train_encoder.py \
  --base jhu-clsp/mmBERT-base \
  --out models/mmbert-ft-v12 \
  --epochs 3 --batch-size 16 --lr 1.8e-5 --fp-weight 1.65 --target-precision 0.99

# 3. Benchmark on 4 CPU threads
python lab/bench.py --onnx models/mmbert-ft-v12 --threshold 0.55 --cases eval_1000.json --prefilter --threads 4 --onnx-batch 8
```

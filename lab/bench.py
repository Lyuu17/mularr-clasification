"""Benchmark small local LLMs and ONNX cross-encoders on messy eD2k release-title classification.

usage:
  python bench.py model [model ...] [--threads N] [--gpu] [--only N] [--cases FILE]
                  [--hybrid | --title-only] [--prefilter] [--batch N]
                  [--llamacpp URL] [--onnx MODEL_DIR [--threshold T] [--onnx-batch N]]

CPU-only by default (num_gpu=0) to mimic the homelab i5-12400; --threads caps cores.
"""
import argparse
import ctypes
import json
import math
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request
import parse

HERE = pathlib.Path(__file__).parent
OLLAMA = "http://localhost:11434/api/chat"
FIELDS = ["same_title", "season", "episode", "language", "resolution", "fake"]

SCHEMA = {
    "type": "object",
    "properties": {
        "same_title": {"type": "boolean"},
        "season": {"type": ["integer", "null"]},
        "episode": {"type": ["integer", "null"]},
        "language": {"enum": ["castellano", "latino", "english", "vose", "dual", "other", "unknown"]},
        "resolution": {"enum": ["sd", "720p", "1080p", "2160p", "unknown"]},
        "fake": {"type": "boolean"},
    },
    "required": FIELDS,
}

SYSTEM = """You classify P2P (eD2k) release file names against a wanted title. Answer only JSON.
same_title: true only if the file is the SAME movie/series as wanted. The file may use the wanted title OR any of its "also known as" titles (translations), ignoring accents, punctuation, a trailing year and "Title, The" word order.
- If the file's show/movie name has EXTRA words beyond those titles that make it a different name, it is a different title: wanted "Lost" vs "Lost in Space" = false; wanted "Fargo" vs "Fargo Files" = false. (Episode names, quality and language tags are not part of the name.)
- False for sequels/prequels, other numbered parts, remakes, other countries' versions, spin-offs, movies of a series, games, or a film with the same name from a different year.
- A full-season pack of the wanted series ("Vikingos Temporada 4 Completa") IS the same title.
season/episode: read the numbering in the file name. Never merge season and episode digits.
- "S04E07", "4x07", "T4 E07", "Temp.4 Cap.7", "Cap.407" -> season 4, episode 7. "12x05" -> season 12, episode 5. A bare "1205" -> season 12, episode 5.
- "6x09-10": use the first episode (9). Full-season pack: season N, episode null.
- Absolute numbering without a season ("Capitulo 85"): season null, episode 85. Movies: both null.
language: castellano (Spain Spanish / "Español" / "Castellano"), latino, english (English scene names without language tag), vose (original audio with Spanish subs), dual (two audio tracks / "Dual" / "Multi" / Castellano+Ingles), other (another original language, e.g. KOREAN), unknown (not stated and not an English scene name).
resolution: 2160p (4K/UHD), 1080p, 720p, sd (DVDRip, HDTV without number, TS/Screener, CAM), unknown (not stated, e.g. BluRay/WEB-DL/WEBRip without number).
fake: look ONLY at the file extension. Video extensions (.avi .mkv .mp4 .m4v .mpg .wmv .mov) or no extension -> false. Anything else (.zip .rar .7z .exe .scr .iso .lnk ...) -> true."""

SCHEMA_H = {
    "type": "object",
    "required": ["same_title", "language"],
    "properties": {
        "same_title": SCHEMA["properties"]["same_title"],
        "language": SCHEMA["properties"]["language"],
    },
}
SYSTEM_H = SYSTEM.split("\nseason/episode:")[0] + "\nlanguage:" + SYSTEM.split("\nlanguage:")[1].split("\nresolution:")[0]

SCHEMA_T = {
    "type": "object",
    "required": ["same_title"],
    "properties": {"same_title": {"type": "boolean"}},
}

SYSTEM_T = """You judge if a P2P (eD2k) release filename is the EXACT SAME movie or series as the wanted item.
Reply ONLY "Y" (yes, exact same title) or "N" (no, different title).
Rules:
- Y if the file uses the wanted title OR any "also known as" title (ignoring accents, punctuation, trailing year, and "Title, The" word order). Episode names, season/episode numbers, quality, codec, and language tags are not part of the title.
- Y for full-season packs of the wanted series ("Vikingos Temporada 4 Completa").
- N if the show/movie name has EXTRA words making a different name ("Lost" vs "Lost in Space", "Dark" vs "Dark Matter", "House" vs "House of the Dragon", "Coco" vs "Coco Chanel").
- N for sequels/prequels/other numbered parts ("Dune" vs "Dune 2", "Toy Story 4" vs "Toy Story 3", "It" vs "It Capitulo 2").
- N for remakes or a different year ("The Office 2005" vs "UK 2001", "Shogun 2024" vs "1980", "Gladiator II 2024" vs "Gladiator 2000").
- N for spin-offs, other-country versions, movies of a TV series, reunions, documentaries, or video games ("La Casa de Papel" vs "Berlin"/"Corea", "Breaking Bad" vs "El Camino"/"Better Call Saul", "The Last of Us" vs "Part II PS4")."""

SYSTEM_BATCH = SYSTEM_T.replace(
    'Reply ONLY "Y" (yes, exact same title) or "N" (no, different title).',
    'You receive a numbered list of filenames for ONE wanted item. Reply ONLY valid JSON: {"matches": [true/false, ...]} with exact same length as the input list.',
)


def current_process_rss_mb():
    """Return current Python process peak working-set / RSS in MB."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        val = getattr(mi, "peak_wset", None) or mi.rss
        return round(val / (1024 * 1024), 1)
    except Exception:
        return None


def external_process_rss_mb(proc_names):
    """Best-effort RSS measurement for local llama-server or ollama processes."""
    if os.name != "nt":
        return None
    try:
        names = ",".join(f"'{p}'" for p in proc_names)
        out = subprocess.check_output(
            ["pwsh", "-NoProfile", "-Command",
             f"(Get-Process -Name {names} -ErrorAction SilentlyContinue | Measure-Object WorkingSet64 -Sum).Sum"],
            text=True, timeout=5,
        ).strip()
        if out:
            return round(float(out) / (1024 * 1024), 1)
    except Exception:
        pass
    return None


def format_wanted(q, include_se=False):
    if q["type"] == "movie":
        wanted = f'movie "{q["title"]}" ({q["year"]})'
    elif include_se:
        wanted = f'series "{q["title"]}" ({q["year"]}) season {q["season"]} episode {q["episode"]}'
    else:
        wanted = f'series "{q["title"]}" ({q["year"]})'
    if q.get("aka"):
        wanted += "; also known as: " + ", ".join(f'"{a}"' for a in q["aka"])
    return wanted


def format_encoder_query(q):
    aka = ", ".join(q.get("aka") or [])
    base = f'{q["type"]}: {q["title"]} ({q["year"]})'
    return f"{base} | aka: {aka}" if aka else base


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))


def decision(q, a):
    """Would the proxy accept this release for the wanted item?"""
    if not a or not a["same_title"] or a["fake"]:
        return False
    if q["type"] == "movie":
        return True
    season_ok = a["season"] == q["season"] or (a["season"] is None and a["episode"] is not None)
    return season_ok and a["episode"] in (q["episode"], None)


def ask_llm(model, q, release, args):
    mode = args.mode
    wanted = format_wanted(q, include_se=(mode == "full"))
    if mode == "title-only":
        sys_prompt = SYSTEM_T
        schema = SCHEMA_T
        num_predict = 1 if args.llamacpp else 16
    elif mode == "hybrid":
        sys_prompt = SYSTEM_H
        schema = SCHEMA_H
        num_predict = 40
    else:
        sys_prompt = SYSTEM
        schema = SCHEMA
        num_predict = 120

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Wanted: {wanted}\nFile: {release}"},
    ]

    t = time.perf_counter()
    if args.llamacpp:
        oai = {
            "messages": messages,
            "temperature": 0,
            "seed": 42,
            "max_tokens": num_predict,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if mode == "title-only":
            oai["grammar"] = 'root ::= "Y" | "N"'
        else:
            oai["response_format"] = {"type": "json_schema", "json_schema": {"schema": schema}}
        r = post(args.llamacpp, oai)
        content = r["choices"][0]["message"]["content"].strip()
    else:
        body = {
            "model": model,
            "stream": False,
            "think": False,
            "format": schema,
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": 2048,
                "num_predict": num_predict,
                "num_thread": args.threads,
                **({} if args.gpu else {"num_gpu": 0}),
            },
            "messages": messages,
        }
        try:
            r = post(OLLAMA, body)
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise
            body.pop("think", None)
            r = post(OLLAMA, body)
        content = r["message"]["content"].strip()
    dt = time.perf_counter() - t

    if mode == "title-only" and args.llamacpp:
        a = {"same_title": content.upper().startswith("Y")}
    else:
        try:
            a = json.loads(content)
        except json.JSONDecodeError:
            return None, dt

    if mode == "title-only":
        a.update(parse.parse(release, q["type"] == "series", include_language=True))
    elif mode == "hybrid":
        a.update(parse.parse(release, q["type"] == "series", include_language=False))
    return a, dt


def ask_llm_batch(model, q, releases, args):
    """Score multiple releases for the same wanted item in one LLM call."""
    wanted = format_wanted(q, include_se=False)
    numbered = "\n".join(f"{i+1}. {r}" for i, r in enumerate(releases))
    schema = {
        "type": "object",
        "required": ["matches"],
        "properties": {
            "matches": {
                "type": "array",
                "items": {"type": "boolean"},
                "minItems": len(releases),
                "maxItems": len(releases),
            }
        },
    }
    messages = [
        {"role": "system", "content": SYSTEM_BATCH},
        {"role": "user", "content": f"Wanted: {wanted}\nFiles:\n{numbered}"},
    ]
    t = time.perf_counter()
    if args.llamacpp:
        oai = {
            "messages": messages,
            "temperature": 0,
            "seed": 42,
            "max_tokens": max(32, 8 * len(releases)),
            "cache_prompt": True,
            "response_format": {"type": "json_schema", "json_schema": {"schema": schema}},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        r = post(args.llamacpp, oai)
        content = r["choices"][0]["message"]["content"].strip()
    else:
        body = {
            "model": model,
            "stream": False,
            "think": False,
            "format": schema,
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": 2048,
                "num_predict": max(32, 8 * len(releases)),
                "num_thread": args.threads,
                **({} if args.gpu else {"num_gpu": 0}),
            },
            "messages": messages,
        }
        try:
            r = post(OLLAMA, body)
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise
            body.pop("think", None)
            r = post(OLLAMA, body)
        content = r["message"]["content"].strip()
    dt = time.perf_counter() - t
    try:
        matches = json.loads(content)["matches"]
        if len(matches) != len(releases):
            matches = (matches + [False] * len(releases))[:len(releases)]
    except Exception:
        matches = [False] * len(releases)
    results = []
    for rel, m in zip(releases, matches):
        a = {"same_title": bool(m)}
        a.update(parse.parse(rel, q["type"] == "series", include_language=True))
        results.append(a)
    return results, dt


class OnnxClassifier:
    """CPU ONNX Runtime cross-encoder / NLI classifier (pure tokenizers, zero torch/transformers import)."""

    def __init__(self, model_dir, threads=4, threshold=None):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        model_path = pathlib.Path(model_dir)
        meta_path = model_path / "classifier_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.threshold = threshold if threshold is not None else float(self.meta.get("threshold", 0.5))
        self.mode = self.meta.get("mode", "binary")  # binary | nli | reranker
        self.max_length = int(self.meta.get("max_length", 160))
        self.entailment_idx = int(self.meta.get("entailment_idx", 0))
        self.contradiction_idx = int(self.meta.get("contradiction_idx", 2))
        self.eos_token_id = int(self.meta.get("eos_token_id", 1))

        onnx_candidates = [
            model_path / "model_quantized.onnx",
            model_path / "model_int8.onnx",
            model_path / "onnx" / "model_quantized.onnx",
            model_path / "model.onnx",
            model_path / "onnx" / "model.onnx",
        ]
        onnx_file = next((p for p in onnx_candidates if p.exists()), None)
        if onnx_file is None:
            raise FileNotFoundError(f"No ONNX model found in {model_path}")
        self.onnx_file = onnx_file

        tok_file = model_path / "tokenizer.json"
        if tok_file.exists():
            self.tok = Tokenizer.from_file(str(tok_file))
            self.tok.enable_truncation(max_length=self.max_length)
            self.tok.enable_padding()
            self.hf_tok = None
        else:
            from transformers import AutoTokenizer
            self.tok = None
            self.hf_tok = AutoTokenizer.from_pretrained(str(model_path))

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def score_batch(self, pairs):
        np = self.np
        if self.tok is not None:
            encs = self.tok.encode_batch(pairs)
            feeds = {
                "input_ids": np.array([e.ids for e in encs], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64),
            }
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)
            if "release_mask" in self.input_names:
                rm = np.zeros_like(feeds["attention_mask"], dtype=np.float32)
                for row_i, e in enumerate(encs):
                    eos_pos = [k for k, tid in enumerate(e.ids) if tid == self.eos_token_id and e.attention_mask[k] == 1]
                    if eos_pos:
                        s0 = eos_pos[0] + 1
                        s1 = eos_pos[1] if len(eos_pos) >= 2 else int(sum(e.attention_mask))
                        if s0 < s1:
                            rm[row_i, s0:s1] = 1.0
                feeds["release_mask"] = rm
        else:
            enc = self.hf_tok(
                [p[0] for p in pairs],
                [p[1] for p in pairs],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in self.input_names}
        logits = self.session.run(None, feeds)[0]
        if logits.ndim == 1 or logits.shape[-1] == 1:
            probs = 1.0 / (1.0 + np.exp(-logits.reshape(-1)))
        elif logits.shape[-1] == 2:
            e = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs = (e / e.sum(axis=-1, keepdims=True))[:, 1]
        else:  # 3-class NLI: entailment vs contradiction
            pair_logits = logits[:, [self.contradiction_idx, self.entailment_idx]]
            e = np.exp(pair_logits - pair_logits.max(axis=-1, keepdims=True))
            probs = (e / e.sum(axis=-1, keepdims=True))[:, 1]
        return probs.tolist()


def summarize(model_label, cases, preds, times, calls, args, rss_mb=None):
    hits = {f: 0 for f in FIELDS + ["decision"]}
    tp = fp = tn = fn = 0
    misses = []
    for c, a in zip(cases, preds):
        for f in FIELDS:
            hits[f] += bool(a) and a.get(f) == c["exp"][f]
        pred_dec = decision(c["q"], a)
        exp_dec = decision(c["q"], c["exp"])
        hits["decision"] += pred_dec == exp_dec
        if pred_dec and exp_dec:
            tp += 1
        elif pred_dec and not exp_dec:
            fp += 1
        elif not pred_dec and not exp_dec:
            tn += 1
        else:
            fn += 1
        if pred_dec != exp_dec:
            tag = "FP" if pred_dec else "FN"
            misses.append(f'  [{tag}] {c["q"]["title"]} ({c["q"]["year"]}) | {c["release"]} -> {a}')
    n = len(cases)
    stimes = sorted(times)
    total_s = sum(times)
    prec = round(100.0 * tp / (tp + fp), 1) if (tp + fp) else 100.0
    rec = round(100.0 * tp / (tp + fn), 1) if (tp + fn) else 100.0
    row = {
        "model": model_label,
        **{f: round(100 * hits[f] / n, 1) for f in hits},
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": prec, "recall": rec,
        "ms_avg": round(1000 * total_s / n, 1),
        "s_avg": round(total_s / n, 3),
        "s_p50": round(stimes[int(0.50 * (n - 1))], 3),
        "s_p95": round(stimes[int(0.95 * (n - 1))], 3),
        "s_total": round(total_s, 2),
        "calls": calls,
        "n": n,
        "rss_mb": rss_mb,
        "threads": args.threads,
        "gpu": args.gpu,
        "mode": args.mode,
        "prefilter": args.prefilter,
        "batch": args.batch if not args.onnx else args.onnx_batch,
        "engine": "onnx" if args.onnx else ("llama.cpp" if args.llamacpp else "ollama"),
        "cases": args.cases,
    }
    return row, misses


def run_onnx(cases, args):
    clf = OnnxClassifier(args.onnx, threads=args.threads, threshold=args.threshold)
    # Warmup
    clf.score_batch([(format_encoder_query(cases[0]["q"]), cases[0]["release"])])

    preds = [None] * len(cases)
    times = [0.0] * len(cases)
    pending_idx = []
    for i, c in enumerate(cases):
        parsed = parse.parse(c["release"], c["q"]["type"] == "series", include_language=True)
        if args.prefilter:
            t0 = time.perf_counter()
            rejected, _ = parse.fast_reject(c["q"], parsed, c["release"])
            dt = time.perf_counter() - t0
            if rejected:
                preds[i] = {"same_title": False, **parsed}
                times[i] = dt
                continue
        pending_idx.append((i, parsed))

    bs = max(1, args.onnx_batch)
    calls = len(pending_idx)
    for start in range(0, len(pending_idx), bs):
        chunk = pending_idx[start:start + bs]
        pairs = [(format_encoder_query(cases[i]["q"]), cases[i]["release"]) for i, _ in chunk]
        t0 = time.perf_counter()
        probs = clf.score_batch(pairs)
        dt = time.perf_counter() - t0
        per_item = dt / len(chunk)
        for (i, parsed), prob in zip(chunk, probs):
            preds[i] = {"same_title": prob >= clf.threshold, "prob": round(prob, 4), **parsed}
            times[i] = per_item

    rss = current_process_rss_mb()
    label = f"onnx:{pathlib.Path(args.onnx).name}@{clf.threshold:.2f}"
    return summarize(label, cases, preds, times, calls, args, rss_mb=rss)


def run_llm(model, cases, args):
    # Warmup (not timed)
    ask_llm(model, cases[0]["q"], cases[0]["release"], args)
    preds = [None] * len(cases)
    times = [0.0] * len(cases)
    calls = 0

    if args.batch > 1 and args.mode == "title-only":
        # Group consecutive cases with the same wanted item (mirrors real Torznab search)
        groups = []
        for i, c in enumerate(cases):
            parsed = parse.parse(c["release"], c["q"]["type"] == "series", include_language=True)
            if args.prefilter:
                t0 = time.perf_counter()
                rejected, _ = parse.fast_reject(c["q"], parsed, c["release"])
                dt = time.perf_counter() - t0
                if rejected:
                    preds[i] = {"same_title": False, **parsed}
                    times[i] = dt
                    continue
            qkey = json.dumps(c["q"], sort_keys=True)
            if not groups or groups[-1][0] != qkey or len(groups[-1][2]) >= args.batch:
                groups.append((qkey, c["q"], [i]))
            else:
                groups[-1][2].append(i)
        for _, q, idxs in groups:
            rels = [cases[i]["release"] for i in idxs]
            res_list, dt = ask_llm_batch(model, q, rels, args)
            calls += 1
            for i, a in zip(idxs, res_list):
                preds[i] = a
                times[i] = dt / len(idxs)
    else:
        for i, c in enumerate(cases):
            if args.prefilter and args.mode == "title-only":
                t0 = time.perf_counter()
                parsed = parse.parse(c["release"], c["q"]["type"] == "series", include_language=True)
                rejected, _ = parse.fast_reject(c["q"], parsed, c["release"])
                dt = time.perf_counter() - t0
                if rejected:
                    preds[i] = {"same_title": False, **parsed}
                    times[i] = dt
                    continue
            a, dt = ask_llm(model, c["q"], c["release"], args)
            calls += 1
            preds[i] = a
            times[i] = dt

    rss = external_process_rss_mb(["llama-server"] if args.llamacpp else ["ollama", "ollama_llama_server"])
    return summarize(model, cases, preds, times, calls, args, rss_mb=rss)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*", help="Model names (Ollama or label for llama.cpp)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--only", type=int, default=None)
    p.add_argument("--cases", default="cases.json")
    p.add_argument("--hybrid", action="store_true")
    p.add_argument("--title-only", action="store_true")
    p.add_argument("--prefilter", action="store_true")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--llamacpp", default=None)
    p.add_argument("--onnx", default=None)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--onnx-batch", type=int, default=1)
    p.add_argument("--no-log", action="store_true")
    args = p.parse_args()
    args.mode = "title-only" if (args.title_only or args.onnx) else ("hybrid" if args.hybrid else "full")
    return args


def main():
    args = parse_args()
    cases_path = pathlib.Path(args.cases)
    if not cases_path.exists():
        cases_path = HERE / args.cases
    cases = json.loads(cases_path.read_text(encoding="utf-8"))[: args.only]
    assert all(set(c["exp"]) == set(FIELDS) for c in cases), "case missing a field"
    out = HERE / "results.jsonl"

    if args.onnx:
        row, misses = run_onnx(cases, args)
        print(json.dumps(row), flush=True)
        if misses:
            print("\n".join(misses), flush=True)
        if not args.no_log:
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        return

    for m in args.models:
        row, misses = run_llm(m, cases, args)
        print(json.dumps(row), flush=True)
        if misses:
            print("\n".join(misses), flush=True)
        if not args.no_log:
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()

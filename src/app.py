"""FastAPI Torznab classifier proxy sitting between Radarr/Sonarr and Mularr.

Rewrites ONLY the Torznab RSS <title> for accepted matches so Radarr/Sonarr parse
quality, language, and season/episode reliably without touching downloaded filenames on disk.
"""
import asyncio
import logging
import os
import pathlib
import time
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager
import httpx
import psutil
from fastapi import FastAPI, Request, Response

import arr_lookup
import cache as cache_mod
import classifier as clf_mod
import parse as title_parse

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("mularr-proxy")

TORZNAB_NS = "http://torznab.com/schemas/2015/feed"
ATOM_NS = "http://www.w3.org/2005/Atom"
ET.register_namespace("torznab", TORZNAB_NS)
ET.register_namespace("atom", ATOM_NS)


def env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def create_app(
    upstream_base: str | None = None,
    classifier: clf_mod.OnnxTitleClassifier | None = None,
    decision_cache: cache_mod.DecisionCache | None = None,
    meta_cache: arr_lookup.ArrMetadataCache | None = None,
    shadow_mode: bool | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    cfg_upstream = (upstream_base or os.getenv("MULARR_URL", "http://mularr:8940")).rstrip("/")
    cfg_shadow = env_bool("SHADOW_MODE", True) if shadow_mode is None else shadow_mode
    cfg_fail_open = env_bool("FAIL_OPEN", True)
    cfg_model_dir = os.getenv("MODEL_DIR", "/models/mmbert-mt-v15")
    cfg_threads = int(os.getenv("OMP_NUM_THREADS", os.getenv("CLASSIFIER_THREADS", "4")))
    cfg_threshold = float(os.getenv("CLASSIFIER_THRESHOLD", "0.55"))
    cfg_cache_db = os.getenv("CACHE_DB", "/data/decisions.db")
    cfg_stop_after = int(os.getenv("STOP_PAGINATING_AFTER_ACCEPTED", "25"))

    state: dict = {
        "upstream": cfg_upstream,
        "shadow": cfg_shadow,
        "fail_open": cfg_fail_open,
        "classifier": classifier,
        "cache": decision_cache,
        "meta": meta_cache,
        "client": http_client,
        "owns_client": http_client is None,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["classifier"] is None:
            log.info("Loading ONNX classifier from %s (threads=%d, threshold=%.2f)", cfg_model_dir, cfg_threads, cfg_threshold)
            state["classifier"] = clf_mod.OnnxTitleClassifier(cfg_model_dir, threads=cfg_threads, threshold=cfg_threshold)
        if state["cache"] is None:
            state["cache"] = cache_mod.DecisionCache(cfg_cache_db)
        if state["meta"] is None:
            state["meta"] = arr_lookup.ArrMetadataCache(
                radarr_url=os.getenv("RADARR_URL", ""),
                radarr_key=os.getenv("RADARR_API_KEY", ""),
                sonarr_url=os.getenv("SONARR_URL", ""),
                sonarr_key=os.getenv("SONARR_API_KEY", ""),
            )
        if state["client"] is None:
            state["client"] = httpx.AsyncClient(timeout=120.0, follow_redirects=True)
        log.info("mularr-classifier-proxy ready (upstream=%s, shadow_mode=%s)", state["upstream"], state["shadow"])
        yield
        if state["owns_client"] and state["client"] is not None:
            await state["client"].aclose()
        if state["cache"] is not None:
            state["cache"].close()

    app = FastAPI(title="mularr-classifier-proxy", lifespan=lifespan)

    @app.get("/health")
    async def health():
        mi = psutil.Process().memory_info()
        return {
            "status": "ok",
            "model": state["classifier"].model_name if state["classifier"] else None,
            "threshold": state["classifier"].threshold if state["classifier"] else None,
            "shadow_mode": state["shadow"],
            "rss_mb": round(mi.rss / (1024 * 1024), 1),
            "cache_entries": state["cache"].count() if state["cache"] else 0,
        }

    @app.get("/debug/recent")
    async def debug_recent(limit: int = 50):
        return {"shadow_mode": state["shadow"], "items": state["cache"].recent_audit(limit=limit)}

    def filter_torznab_xml(xml_bytes: bytes, wanted: dict) -> tuple[bytes, dict]:
        t0 = time.perf_counter()
        root = ET.fromstring(xml_bytes)
        channel = root.find("channel")
        if channel is None:
            return xml_bytes, {"raw": 0, "accepted": 0, "rejected": 0, "ms": 0}

        items = channel.findall("item")
        if not items:
            return xml_bytes, {"raw": 0, "accepted": 0, "rejected": 0, "ms": 0}

        clf: clf_mod.OnnxTitleClassifier = state["classifier"]
        dcache: cache_mod.DecisionCache = state["cache"]
        shadow: bool = state["shadow"]
        is_series = wanted["type"] == "series"
        wanted_label = f"{wanted['type']}:{wanted['title']}({wanted.get('year')})"
        if is_series and wanted.get("season") is not None:
            wanted_label += f" S{wanted['season']:02d}" + (f"E{wanted['episode']:02d}" if wanted.get("episode") is not None else "")
        model_ver = f"{clf.model_name}@{clf.threshold:.2f}:f8"
        query_str = clf_mod.format_query(wanted)

        results: list[dict | None] = [None] * len(items)
        to_score: list[tuple[int, str, str, dict]] = []
        cache_rows: list[tuple] = []
        now_ts = time.time()

        for idx, elem in enumerate(items):
            raw_title = (elem.findtext("title") or "").strip()
            ckey = dcache.make_key(wanted, raw_title, model_ver)
            cached = dcache.get(ckey)
            if cached is not None:
                results[idx] = {**cached, "cached": True, "raw": raw_title}
                continue
            parsed = title_parse.parse(raw_title, is_series, include_language=True)
            rej, reason = title_parse.fast_reject(wanted, parsed, raw_title)
            if rej:
                cache_rows.append((ckey, 0, 0.0, reason or "prefilter", "", now_ts))
                results[idx] = {"accepted": False, "prob": 0.0, "reason": reason or "prefilter", "synthesized": "", "cached": False, "raw": raw_title}
                continue
            to_score.append((idx, ckey, raw_title, parsed))

        if to_score:
            pairs = [(query_str, r) for _, _, r, _ in to_score]
            if hasattr(clf, "predict_many"):
                preds = clf.predict_many(pairs)
            else:
                preds = [{"prob": p, "attrs": [], "ripper": None} for p in clf.score_many(pairs)]
            for (idx, ckey, raw_title, parsed), pred in zip(to_score, preds):
                prob = float(pred["prob"])
                ok = prob >= clf.threshold
                syn = title_parse.format_arr_title(wanted, parsed, raw_title, model_meta=pred) if ok else ""
                reason = "model_accept" if ok else "model_reject"
                cache_rows.append((ckey, int(ok), prob, reason, syn, now_ts))
                results[idx] = {"accepted": ok, "prob": prob, "reason": reason, "synthesized": syn, "cached": False, "raw": raw_title}

        dcache.put_many(cache_rows)

        accepted_n = rejected_n = 0
        now_ts = time.time()
        audit_rows = []
        for elem, res in zip(items, results):
            assert res is not None
            audit_rows.append(
                (
                    now_ts,
                    wanted_label,
                    res["raw"],
                    int(res["accepted"]),
                    float(res["prob"]),
                    res["reason"],
                    res["synthesized"],
                    int(res["cached"]),
                    int(shadow),
                )
            )
            if res["accepted"]:
                accepted_n += 1
                if not shadow and res["synthesized"]:
                    t_elem = elem.find("title")
                    if t_elem is not None:
                        t_elem.text = res["synthesized"]
            else:
                rejected_n += 1
                if not shadow:
                    channel.remove(elem)
        dcache.log_audit_many(audit_rows)

        is_season_search = is_series and wanted.get("episode") is None
        if not shadow and not is_season_search and cfg_stop_after > 0 and accepted_n >= cfg_stop_after:
            # Stop Radarr/Sonarr from re-querying slow upstream pages once we already have plenty of matches
            for child in list(channel):
                if child.tag.endswith("}response") or child.tag == "response":
                    off = int(child.attrib.get("offset", "0") or 0)
                    child.attrib["total"] = str(off + accepted_n)

        ms = round((time.perf_counter() - t0) * 1000, 1)
        out_bytes = xml_bytes if shadow else ET.tostring(root, encoding="utf-8", xml_declaration=True)
        return out_bytes, {"raw": len(items), "accepted": accepted_n, "rejected": rejected_n, "scored": len(to_score), "ms": ms}

    @app.api_route("/{full_path:path}", methods=["GET"])
    async def proxy_torznab(full_path: str, request: Request):
        params = dict(request.query_params)
        upstream_url = f"{state['upstream']}/{full_path.lstrip('/')}"
        client: httpx.AsyncClient = state["client"]
        try:
            resp = await client.get(upstream_url, params=params)
        except httpx.HTTPError as exc:
            log.warning("Upstream Mularr request failed (%s t=%s q=%s): %s", full_path, params.get("t"), params.get("q"), exc)
            return Response(content=b"Upstream error", status_code=502)
        content_type = resp.headers.get("content-type", "application/xml; charset=utf-8")

        action = (params.get("t") or "").lower()
        if resp.status_code != 200 or action not in ("movie", "tvsearch", "search"):
            if resp.status_code != 200:
                log.warning("Upstream Mularr returned %d for t=%s q=%s", resp.status_code, action, params.get("q"))
            return Response(content=resp.content, status_code=resp.status_code, media_type=content_type)

        wanted = await state["meta"].resolve(params, client)
        if wanted is None:
            return Response(content=resp.content, status_code=resp.status_code, media_type=content_type)

        try:
            out_xml, stats = await asyncio.to_thread(filter_torznab_xml, resp.content, wanted)
            log.info(
                "torznab %s '%s' shadow=%s raw=%d scored=%d accepted=%d rejected=%d (%.1f ms)",
                wanted["type"], wanted["title"], state["shadow"],
                stats["raw"], stats.get("scored", 0), stats["accepted"], stats["rejected"], stats["ms"],
            )
            return Response(content=out_xml, status_code=200, media_type="application/xml; charset=utf-8")
        except Exception as exc:
            log.exception("Classification failed: %s", exc)
            if state["fail_open"]:
                return Response(content=resp.content, status_code=200, media_type=content_type)
            return Response(content=b"Classifier error", status_code=500)

    return app


app = create_app()

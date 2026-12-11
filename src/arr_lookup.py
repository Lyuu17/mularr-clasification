"""Cached read-only metadata resolver for Radarr & Sonarr (/api/v3/movie & /api/v3/series).

Resolves Torznab query parameters (imdbid, tmdbid, tvdbid, q, season, ep) into a canonical
`wanted` dict with Latin-script alternateTitles (AKAs) so multilingual releases match reliably.
"""
import re
import time
import unicodedata
import httpx


def _norm(text: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFD", text or "") if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _is_latin_ish(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    latin = sum(1 for c in letters if "LATIN" in unicodedata.name(c, ""))
    return (latin / len(letters)) >= 0.7


def _clean_akas(title: str, original: str | None, alternates: list[str], limit: int = 6) -> list[str]:
    seen = {_norm(title)}
    latin_akas, other_akas = [], []
    extra = []
    if re.search(r"\band\b", title, re.I):
        extra.append(re.sub(r"\band\b", "y", title, flags=re.I))
    raw = ([original] if original else []) + alternates + extra
    for a in raw:
        if not a:
            continue
        nk = _norm(a)
        if not nk or nk in seen:
            continue
        seen.add(nk)
        if _is_latin_ish(a):
            latin_akas.append(a.strip())
        else:
            other_akas.append(a.strip())
    return (latin_akas + other_akas)[:limit]


class ArrMetadataCache:
    def __init__(
        self,
        radarr_url: str = "",
        radarr_key: str = "",
        sonarr_url: str = "",
        sonarr_key: str = "",
        ttl_seconds: int = 900,
    ):
        self.radarr_url = radarr_url.rstrip("/")
        self.radarr_key = radarr_key
        self.sonarr_url = sonarr_url.rstrip("/")
        self.sonarr_key = sonarr_key
        self.ttl = ttl_seconds
        self._movies_ts = 0.0
        self._series_ts = 0.0
        self._movies: list[dict] = []
        self._series: list[dict] = []

    async def _refresh_movies(self, client: httpx.AsyncClient) -> None:
        if not self.radarr_url or not self.radarr_key:
            return
        if (time.time() - self._movies_ts) < self.ttl and self._movies:
            return
        try:
            r = await client.get(
                f"{self.radarr_url}/api/v3/movie",
                headers={"X-Api-Key": self.radarr_key},
                timeout=10.0,
            )
            r.raise_for_status()
            parsed = []
            for m in r.json():
                title = m.get("title") or ""
                alts = [a.get("title") for a in m.get("alternateTitles") or [] if a.get("title")]
                parsed.append(
                    {
                        "type": "movie",
                        "title": title,
                        "year": m.get("year"),
                        "imdbid": (m.get("imdbId") or "").lstrip("t"),
                        "tmdbid": str(m.get("tmdbId") or ""),
                        "aka": _clean_akas(title, m.get("originalTitle"), alts),
                        "keys": {_norm(title)} | {_norm(a) for a in alts if a},
                    }
                )
            self._movies = parsed
            self._movies_ts = time.time()
        except Exception:
            pass

    async def _refresh_series(self, client: httpx.AsyncClient) -> None:
        if not self.sonarr_url or not self.sonarr_key:
            return
        if (time.time() - self._series_ts) < self.ttl and self._series:
            return
        try:
            r = await client.get(
                f"{self.sonarr_url}/api/v3/series",
                headers={"X-Api-Key": self.sonarr_key},
                timeout=10.0,
            )
            r.raise_for_status()
            parsed = []
            for s in r.json():
                title = s.get("title") or ""
                alts = [a.get("title") for a in s.get("alternateTitles") or [] if a.get("title")]
                parsed.append(
                    {
                        "type": "series",
                        "title": title,
                        "year": s.get("year"),
                        "imdbid": (s.get("imdbId") or "").lstrip("t"),
                        "tvdbid": str(s.get("tvdbId") or ""),
                        "aka": _clean_akas(title, None, alts),
                        "keys": {_norm(title)} | {_norm(a) for a in alts if a},
                    }
                )
            self._series = parsed
            self._series_ts = time.time()
        except Exception:
            pass

    async def resolve(self, params: dict, client: httpx.AsyncClient) -> dict | None:
        t = (params.get("t") or "").lower()
        q_str = (params.get("q") or "").strip()
        imdb = (params.get("imdbid") or "").lstrip("t").strip()
        tmdb = str(params.get("tmdbid") or "").strip()
        tvdb = str(params.get("tvdbid") or "").strip()
        season = int(params["season"]) if str(params.get("season") or "").isdigit() else None
        ep = int(params["ep"]) if str(params.get("ep") or "").isdigit() else None

        # Empty RSS sync (no query and no IDs) -> nothing to classify
        if not (q_str or imdb or tmdb or tvdb):
            return None

        if t == "movie" or tmdb:
            await self._refresh_movies(client)
            hit = None
            for m in self._movies:
                if (tmdb and m["tmdbid"] == tmdb) or (imdb and m["imdbid"] == imdb):
                    hit = m
                    break
            if hit is None and q_str:
                nq = _norm(q_str)
                hit = next((m for m in self._movies if nq in m["keys"]), None)
            if hit:
                return {"type": "movie", "title": hit["title"], "year": hit["year"], "aka": hit["aka"]}
            if q_str:
                return {"type": "movie", "title": q_str, "year": None, "aka": []}
            return None

        if t == "tvsearch" or tvdb or season is not None or ep is not None:
            await self._refresh_series(client)
            hit = None
            for s in self._series:
                if (tvdb and s["tvdbid"] == tvdb) or (imdb and s["imdbid"] == imdb):
                    hit = s
                    break
            if hit is None and q_str:
                nq = _norm(q_str)
                hit = next((s for s in self._series if nq in s["keys"]), None)
            if hit:
                return {
                    "type": "series",
                    "title": hit["title"],
                    "year": hit["year"],
                    "season": season,
                    "episode": ep,
                    "aka": hit["aka"],
                }
            if q_str:
                return {"type": "series", "title": q_str, "year": None, "season": season, "episode": ep, "aka": []}
            return None

        return None

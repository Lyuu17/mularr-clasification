"""Cached read-only metadata resolver for Radarr & Sonarr (/api/v3/movie & /api/v3/series).

Resolves Torznab query parameters (imdbid, tmdbid, tvdbid, q, season, ep) into a canonical
`wanted` dict with Latin-script alternateTitles (AKAs) so multilingual releases match reliably.
"""
import logging
import re
import time
import unicodedata
import httpx

log = logging.getLogger("mularr-proxy")


def _norm(text: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFD", text or "") if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _strip_article(norm_text: str) -> str:
    return re.sub(r"^(?:the|a|an|el|la|los|las|un|una)\s+", "", norm_text).strip()


def _keys_for(titles: list[str]) -> set[str]:
    out: set[str] = set()
    for t in titles:
        if not t:
            continue
        nk = _norm(t)
        if nk:
            out.add(nk)
            sa = _strip_article(nk)
            if sa:
                out.add(sa)
    return out


def _parse_cats(cat_param: str | None) -> tuple[bool, bool]:
    """Return (is_movie_cat, is_tv_cat) from Torznab comma-separated cat= param."""
    is_movie = is_tv = False
    for tok in (cat_param or "").split(","):
        tok = tok.strip()
        if tok.isdigit():
            c = int(tok)
            if 2000 <= c < 3000:
                is_movie = True
            elif 5000 <= c < 6000:
                is_tv = True
    return is_movie, is_tv


def _parse_search_query(q_str: str, is_tv: bool) -> tuple[str, int | None, int | None, int | None]:
    """Extract (clean_title, year, season, episode) from a Torznab q= query string.

    Examples:
      'Empty Man 2020' -> ('Empty Man', 2020, None, None)
      'Mandalorian S01E03' -> ('Mandalorian', None, 1, 3)
      'Breaking Bad S02' -> ('Breaking Bad', None, 2, None)
      'Blade Runner 2049 2017' -> ('Blade Runner 2049', 2017, None, None)
    """
    s = q_str.strip()
    season: int | None = None
    ep: int | None = None
    year: int | None = None

    m = re.search(r"\bS(\d{1,2})\s*E(\d{1,3})\s*$", s, re.I)
    if m:
        season, ep = int(m.group(1)), int(m.group(2))
        s = s[: m.start()].strip()
    else:
        m = re.search(r"\b(\d{1,2})x(\d{1,3})\s*$", s, re.I)
        if m:
            season, ep = int(m.group(1)), int(m.group(2))
            s = s[: m.start()].strip()
        elif is_tv:
            m = re.search(r"\bS(\d{1,2})\s*$", s, re.I)
            if m:
                season = int(m.group(1))
                s = s[: m.start()].strip()

    # Trailing 4-digit year (e.g. 'Empty Man 2020' or 'Blade Runner 2049 2017')
    my = re.search(r"[\s(]+(19\d{2}|20[0-3]\d)\)?\s*$", s)
    if my and my.start() > 0:
        cand_title = s[: my.start()].strip()
        if cand_title:
            year = int(my.group(1))
            s = cand_title

    return s, year, season, ep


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
                orig = m.get("originalTitle") or ""
                alts = [a.get("title") for a in m.get("alternateTitles") or [] if a.get("title")]
                parsed.append(
                    {
                        "type": "movie",
                        "title": title,
                        "year": m.get("year"),
                        "imdbid": (m.get("imdbId") or "").lstrip("t"),
                        "tmdbid": str(m.get("tmdbId") or ""),
                        "aka": _clean_akas(title, orig or None, alts),
                        "keys": _keys_for([title, orig, *alts]),
                    }
                )
            self._movies = parsed
            self._movies_ts = time.time()
            log.info("Loaded %d movies from Radarr", len(parsed))
        except Exception as exc:
            log.warning("Radarr metadata refresh failed: %s", exc)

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
                        "keys": _keys_for([title, *alts]),
                    }
                )
            self._series = parsed
            self._series_ts = time.time()
            log.info("Loaded %d series from Sonarr", len(parsed))
        except Exception as exc:
            log.warning("Sonarr metadata refresh failed: %s", exc)

    @staticmethod
    def _match_by_query(items: list[dict], raw_q: str, clean_title: str, q_year: int | None) -> dict | None:
        if not raw_q:
            return None
        # First try full raw query (preserves titles ending in a year like 'Blade Runner 2049')
        raw_keys = _keys_for([raw_q])
        exact_raw = [it for it in items if raw_keys & it["keys"]]
        if exact_raw:
            return exact_raw[0]
        # Next try cleaned title (trailing year / SxxExx stripped)
        title_keys = _keys_for([clean_title])
        cands = [it for it in items if title_keys & it["keys"]]
        if not cands:
            return None
        if q_year is not None:
            for it in cands:
                if it.get("year") == q_year:
                    return it
            for it in cands:
                if it.get("year") is not None and abs(int(it["year"]) - q_year) <= 1:
                    return it
        return cands[0]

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

        is_movie_cat, is_tv_cat = _parse_cats(params.get("cat"))
        is_explicit_tv = t == "tvsearch" or bool(tvdb) or season is not None or ep is not None or (is_tv_cat and not is_movie_cat)
        is_explicit_movie = t == "movie" or bool(tmdb) or (is_movie_cat and not is_tv_cat)

        clean_title, q_year, q_season, q_ep = _parse_search_query(q_str, is_tv=is_explicit_tv)
        if season is None and q_season is not None:
            season = q_season
        if ep is None and q_ep is not None:
            ep = q_ep
        if (season is not None or ep is not None) and not is_explicit_movie:
            is_explicit_tv = True

        if is_explicit_movie and not is_explicit_tv:
            await self._refresh_movies(client)
            hit = None
            for m in self._movies:
                if (tmdb and m["tmdbid"] == tmdb) or (imdb and m["imdbid"] == imdb):
                    hit = m
                    break
            if hit is None and q_str:
                hit = self._match_by_query(self._movies, q_str, clean_title, q_year)
            if hit:
                return {"type": "movie", "title": hit["title"], "year": hit["year"], "aka": hit["aka"]}
            if q_str:
                return {"type": "movie", "title": clean_title or q_str, "year": q_year, "aka": []}
            return None

        if is_explicit_tv:
            await self._refresh_series(client)
            hit = None
            for s in self._series:
                if (tvdb and s["tvdbid"] == tvdb) or (imdb and s["imdbid"] == imdb):
                    hit = s
                    break
            if hit is None and q_str:
                hit = self._match_by_query(self._series, q_str, clean_title, q_year)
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
                return {"type": "series", "title": clean_title or q_str, "year": q_year, "season": season, "episode": ep, "aka": []}
            return None

        # Generic t=search with no/mixed cat -> check Radarr & Sonarr caches, then default to movie
        if t == "search" and q_str:
            await self._refresh_movies(client)
            hit = self._match_by_query(self._movies, q_str, clean_title, q_year)
            if hit:
                return {"type": "movie", "title": hit["title"], "year": hit["year"], "aka": hit["aka"]}
            await self._refresh_series(client)
            hit = self._match_by_query(self._series, q_str, clean_title, q_year)
            if hit:
                return {
                    "type": "series",
                    "title": hit["title"],
                    "year": hit["year"],
                    "season": season,
                    "episode": ep,
                    "aka": hit["aka"],
                }
            return {"type": "movie", "title": clean_title or q_str, "year": q_year, "aka": []}

        return None

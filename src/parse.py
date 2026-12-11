"""Deterministic part of the classifier: season/episode, resolution, fake, language, source, pre-filter & *arr title formatting. No LLM."""
import re

VIDEO = {
    "avi", "mkv", "mp4", "m4v", "mpg", "mpeg", "wmv", "mov",
    "ogm", "divx", "ts", "m2ts", "flv", "webm", "vob", "rmvb",
}
FAKE_EXTS = {
    "exe", "scr", "rar", "zip", "7z", "iso", "lnk", "bat", "cmd", "msi",
    "vbs", "js", "apk", "url", "txt", "nfo", "pdf", "jpg", "jpeg", "png",
    "gif", "webp", "bmp", "svg", "ico", "mp3", "flac", "wav", "ogg", "aac",
    "wma", "pkg", "dmg", "bin", "cue", "cab", "gz", "tar", "bz2", "xz",
    "com", "pif", "jar", "ps1", "part", "html", "htm", "doc", "docx",
    "epub", "mobi", "lit", "azw", "azw3", "kfx", "cbr", "cbz", "torrent",
    "srt", "ass", "ssa", "sub", "idx", "sup", "vsmeta", "mta", "m3u", "pls",
    "ini", "xml", "json", "sfv", "md5", "sha1", "par", "par2", "nzb", "log",
    "dat", "cfg", "overlay",
    # Retro/console ROMs
    "gg", "nes", "snes", "sfc", "gba", "gbc", "gb", "nds", "n64", "md",
    "sms", "rom", "chd", "nsp", "xci", "cia", "vpk", "cso",
}
CODEC_BITRATE_NUMS = {264, 265, 192, 256, 320, 384, 448, 512, 640, 768, 1536}

PATTERNS = [  # (regex, kind) tried in order; kind: se = season+episode, abs = absolute ep, s = season pack
    (r"(?<![a-zA-Z0-9])S(\d{1,2})[\s._-]?E(\d{1,3})(?![a-zA-Z0-9])", "se"),
    (r"(?<![a-zA-Z0-9])(\d{1,2})xE?(\d{1,3})(?![a-zA-Z0-9])", "se"),
    (r"\bT(?:emp(?:orada)?)?\.?\s*(\d{1,2})[\]\)\s._-]*(?:E|C|Cap(?:itulo|ítulo)?\.?)\s*(\d{1,3})\b", "se"),
    (r"\bCaps\.\s*(\d{1,2})\d{2}\s*-\s*\d{3,4}\b", "s"),  # Caps.401-410 = season pack
    (r"\bCaps?\.\s*(\d{1,2})(\d{2})\b", "se"),            # Cap.203
    (r"\bCap(?:itulo|ítulo)\s*(\d{1,4})\b", "abs"),       # Capitulo 120
    (r"\b(?:Temporada|Temp\.?|Season|T)\s*(\d{1,2})\b", "s"),
    (r"(?<![\d.a-zA-Z])(\d{1,2})(\d{2})(?![\dpkK])", "bare_se"),  # bare 203 / 3501 (years/codecs filtered below)
]


def season_episode(name, is_series):
    if not is_series:
        return None, None
    for rx, kind in PATTERNS:
        for m in re.finditer(rx, name, re.I):
            if kind == "bare_se":
                s, e = int(m[1]), int(m[2])
                num = int(m[0])
                if 1900 <= num <= 2099 or num in (480, 576, 720, 1080, 2160) or num in CODEC_BITRATE_NUMS or e == 0:
                    continue
                return s, e
            if kind == "se":
                return int(m[1]), int(m[2])
            if kind == "abs":
                return None, int(m[1])
            return int(m[1]), None
    return None, None


def resolution(name):
    n = name.lower()
    if re.search(r"\b2160[pi]?\b|\b4k\b|\buhd\b|\b3840x\d{3,4}p?\b", n):
        return "2160p"
    if re.search(r"\bm?1080[pi]?\b|\b1920x\d{3,4}p?\b", n):
        return "1080p"
    if re.search(r"\bm?720[pi]?\b|\b1280x\d{3,4}p?\b", n):
        return "720p"
    if re.search(r"dvd|hdtv|\bts\b|screener|\bcam\b|vhs|\b480[pi]?\b|\b576[pi]?\b|\bxvid\b|\bdivx\b|tvrip|satrip", n):
        return "sd"
    return "unknown"


def fake(name):
    s = name.strip()
    if "@synoeastream" in s.lower():
        return True
    if re.search(r"\.(?:gif|jpe?g|png|webp)\.(?:v\d+|cache)\b|\.(?:epub|pdf|mobi|azw3?)_\d+$", s, re.I):
        return True
    m = re.search(r"\.([a-z0-9]{2,7})$", s, re.I)
    if not m:
        return False
    ext = m[1].lower()
    if ext in VIDEO:
        return False
    return ext in FAKE_EXTS


def language(name):
    n = name.lower()
    cast = re.search(r"castellano|espa[nñ]ol|\bspanish\b|\bcast\b|\besp\b|\bspa\b|[\[\(]es[\]\)]", n)
    eng = re.search(r"ingl[eé]s|\benglish\b|\beng\b", n)
    multi = re.search(r"\bdual\b|\bmulti(?!-?subs?)\b", n)
    if multi or (cast and eng):
        return "dual"
    if re.search(r"\bv\.?o\.?s\.?e\.?\b|\bv\.?o\.?s\b|\bvo\s+subs?\b|subtitulad", n):
        return "vose"
    if re.search(r"\blatino\b|\blat\b|\besp[\s._-]*lat\b", n):
        return "latino"
    if cast:
        return "castellano"
    if re.search(r"\b(korean|japanese|french|truefrench|vff|vfq|german|deutsch|italian|alem[aá]n|franc[eé]s|italiano|japon[eé]s|catal[aà]n?|coreano|ruso|chino|portugu[eé]s|ita|fre|fra|ger|deu|jpn|kor|rus|pol|cat)\b", n):
        return "other"
    s = name.strip()
    if " " not in s and s.count(".") >= 2:
        return "english"  # dotted scene name without language tag
    return "unknown"


def source(name):
    n = name.lower()
    for rx, tag in (
        (r"webrip", "WEBRip"),
        (r"web-?dl|\bweb\b", "WEB-DL"),
        (r"bdremux|\bremux\b", "BluRay Remux"),
        (r"blu-?ray|bdrip|brrip|microhd", "BluRay"),
        (r"hdtv", "HDTV"),
        (r"dvdrip|dvd", "DVDRip"),
        (r"screener|\bts\b|\bcam\b", "TS"),
    ):
        if re.search(rx, n):
            return tag
    return ""


def explicit_year(name):
    """Extract an unambiguous release year (1920..2035) if present."""
    years = [int(y) for y in re.findall(r"(?<!\d)(19[2-9]\d|20[0-3]\d)(?!\d)", name)]
    return years[-1] if years else None


_TRACKER_PREFIX_RX = re.compile(
    r"^(?:\[\s*(?:kad(?:\s+[^\]]+)?|ed2k(?:\s+[^\]]+)?|emule[^\]]*|www\.[^\]]+|[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:org|com|net|es|tv|to|io|me|info|cc|xyz|eu))\s*\]\s*)+",
    re.I,
)


def strip_tracker_prefix(name: str) -> str:
    """Strip leading Mularr/eD2k network tags like '[kad emule-qt.org] ' before model scoring."""
    cleaned = _TRACKER_PREFIX_RX.sub("", name.strip()).strip()
    return cleaned or name.strip()


def parse(name, is_series, include_language=False):
    s, e = season_episode(name, is_series)
    res = {"season": s, "episode": e, "resolution": resolution(name), "fake": fake(name)}
    if include_language:
        res["language"] = language(name)
    return res


_EXPLICIT_TV_RX = re.compile(
    r"(?<![a-zA-Z0-9])S\d{1,2}[\s._-]?E\d{1,3}(?![a-zA-Z0-9])|(?<![a-zA-Z0-9])\d{1,2}xE?\d{2,3}(?![a-zA-Z0-9])|\bTemporada\s*\d{1,2}\b|\bCaps?\.\s*\d{3,4}\b",
    re.I,
)


def fast_reject(q, parsed, release_name=""):
    """Deterministically reject candidates that cannot satisfy `q` before calling any ML model."""
    if parsed["fake"]:
        return True, "fake_extension"
    if q["type"] == "movie" and release_name:
        if _EXPLICIT_TV_RX.search(release_name):
            return True, "tv_episode_for_movie"
        if q.get("year"):
            qy = int(q["year"])
            title_years = set(re.findall(r"(?<!\d)(19[2-9]\d|20[0-4]\d)(?!\d)", q["title"]))
            file_years = [int(y) for y in re.findall(r"(?<!\d)(19[2-9]\d|20[0-3]\d)(?!\d)", release_name) if y not in title_years]
            if file_years and not any(abs(fy - qy) <= 1 for fy in file_years):
                return True, f"wrong_movie_year:{file_years}!={qy}"
    if q["type"] == "series":
        qs, qe = q.get("season"), q.get("episode")
        s, e = parsed["season"], parsed["episode"]
        if qs is not None:
            season_ok = (s == qs) or (s is None and e is not None)
            if not season_ok:
                return True, f"wrong_season:{s}!={qs}"
        if qe is not None and e is not None and e != qe:
            return True, f"wrong_episode:{e}!={qe}"
    return False, None


_LANG_ARR_TAG = {
    "castellano": "SPANiSH",
    "latino": "LATiNO",
    "dual": "MULTi SPANiSH",
    "vose": "VOSE",
    "english": "ENGLiSH",
    "other": "",
    "unknown": "",
}

_OTHER_LANG_ARR_TAGS = (
    (r"\b(?:italian|italiano|ita)\b", "ITALiAN"),
    (r"\b(?:french|franc[eé]s|truefrench|vff|vfq|fre|fra)\b", "FRENCH"),
    (r"\b(?:german|alem[aá]n|deutsch|ger|deu)\b", "GERMAN"),
    (r"\b(?:russian|ruso|rus)\b", "RUSSiAN"),
    (r"\b(?:portuguese|portugu[eé]s|pt-?br)\b", "PORTUGUESE"),
    (r"\b(?:polish|polaco|pol)\b", "POLiSH"),
    (r"\b(?:japanese|japon[eé]s|jpn)\b", "JAPANESE"),
    (r"\b(?:korean|coreano|kor)\b", "KOREAN"),
    (r"\b(?:chinese|chino|chi|zho)\b", "CHiNESE"),
    (r"\b(?:catal[aà]n?|cat)\b", "CATALAN"),
)


def _other_lang_arr_tag(release_name: str) -> str:
    n = release_name.lower()
    tags = [tag for rx, tag in _OTHER_LANG_ARR_TAGS if re.search(rx, n)]
    if not tags:
        return ""
    has_eng = bool(re.search(r"ingl[eé]s|\benglish\b|\beng\b", n))
    if has_eng:
        return " ".join(["MULTi", *tags, "ENGLiSH"])
    if len(tags) > 1:
        return " ".join(["MULTi", *tags])
    return tags[0]


def format_arr_title(q, parsed, release_name=""):
    """Synthesize a clean Radarr/Sonarr-parseable Torznab <title> without altering disk filenames."""
    parts = [q["title"]]
    if q.get("year"):
        parts.append(f"({q['year']})")
    if q["type"] == "series":
        s, e = parsed.get("season"), parsed.get("episode")
        if s is not None and e is not None:
            parts.append(f"S{s:02d}E{e:02d}")
        elif s is not None:
            parts.append(f"S{s:02d}")
        elif e is not None:
            parts.append(f"E{e:03d}")
    res = parsed.get("resolution")
    if res and res != "unknown":
        parts.append("480p" if res == "sd" else res)
    src = source(release_name) if release_name else ""
    if src:
        parts.append(src)
    lang = parsed.get("language") or (language(release_name) if release_name else "unknown")
    lang_tag = _other_lang_arr_tag(release_name) if (lang == "other" and release_name) else _LANG_ARR_TAG.get(lang, "")
    if lang_tag:
        parts.append(lang_tag)
    return " ".join(parts)


if __name__ == "__main__":  # self-check against the dataset's non-LLM fields
    import json, pathlib, sys
    name = sys.argv[1] if len(sys.argv) > 1 else "cases.json"
    cases = json.loads((pathlib.Path(__file__).parent / name).read_text(encoding="utf-8"))
    bad = lang_bad = 0
    for c in cases:
        got = parse(c["release"], c["q"]["type"] == "series")
        want = {k: c["exp"][k] for k in got}
        if got != want:
            bad += 1
            print(c["release"], "\n   got ", got, "\n   want", want)
        if language(c["release"]) != c["exp"]["language"]:
            lang_bad += 1
            print("LANG", c["release"], "got", language(c["release"]), "want", c["exp"]["language"])
    print(f"{len(cases) - bad}/{len(cases)} parsed exactly, language {len(cases) - lang_bad}/{len(cases)}")

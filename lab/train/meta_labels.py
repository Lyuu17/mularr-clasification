"""Multi-task metadata schema & high-precision training annotator for mmBERT-base.

Defines:
  - ATTR_LABELS: 50 normalized release attributes (video codec, HDR/10bit, audio,
    edition/flags, streaming service, Spanish trackers) predicted by Head 2.
  - BIO_LABELS: O / B-RIPPER / I-RIPPER predicted by Head 3 (open-vocabulary ripper tagger).
  - High-precision weak/gold annotators for building training data + evaluation.
"""
import re

ATTR_LABELS = [
    # Video encoding (8)
    "codec:AV1",
    "codec:x265",
    "codec:H.265",
    "codec:x264",
    "codec:H.264",
    "codec:XviD",
    "codec:DivX",
    "codec:VP9",
    # Dynamic range & bit depth (5)
    "hdr:DV",
    "hdr:HDR10+",
    "hdr:HDR10",
    "hdr:HDR",
    "bit:10bit",
    # Audio encoding (11)
    "audio:TrueHD",
    "audio:Atmos",
    "audio:DTS-HD MA",
    "audio:DTS",
    "audio:DDP5.1",
    "audio:EAC3",
    "audio:AC3",
    "audio:AAC",
    "audio:Opus",
    "audio:FLAC",
    "audio:MP3",
    # Edition / Cut / Release flags (13)
    "ed:Extended",
    "ed:Unrated",
    "ed:Directors Cut",
    "ed:Final Cut",
    "ed:Theatrical",
    "ed:IMAX",
    "ed:Remastered",
    "ed:Uncut",
    "ed:Open Matte",
    "ed:3D",
    "flag:PROPER",
    "flag:REPACK",
    "flag:Hybrid",
    # Streaming services (8)
    "svc:AMZN",
    "svc:NF",
    "svc:DSNP",
    "svc:HMAX",
    "svc:ATVP",
    "svc:PMTP",
    "svc:HULU",
    "svc:MA",
    # Spanish trackers / communities (6 - matches Radarr/Sonarr Spanish-by-name CFs)
    "trk:HispaShare",
    "trk:Hispamula",
    "trk:GrupoTS",
    "trk:GrupoHDS",
    "trk:TusSeries",
    "trk:HD-Spain",
]

ATTR_TO_IDX = {a: i for i, a in enumerate(ATTR_LABELS)}
BIO_LABELS = ["O", "B-RIPPER", "I-RIPPER"]

_ATTR_PATTERNS = {
    # Video encoding
    "codec:AV1": re.compile(r"(?<![a-z0-9])av1(?![a-z0-9])", re.I),
    "codec:x265": re.compile(r"(?<![a-z0-9])x\.?265(?![a-z0-9])", re.I),
    "codec:H.265": re.compile(r"(?<![a-z0-9])(?:h[ .]?265|hevc)(?![a-z0-9])", re.I),
    "codec:x264": re.compile(r"(?<![a-z0-9])x\.?264(?![a-z0-9])", re.I),
    "codec:H.264": re.compile(r"(?<![a-z0-9])(?:h[ .]?264|avc)(?![a-z0-9])", re.I),
    "codec:XviD": re.compile(r"(?<![a-z0-9])xvid(?![a-z0-9])", re.I),
    "codec:DivX": re.compile(r"(?<![a-z0-9])divx\d?(?![a-z0-9])", re.I),
    "codec:VP9": re.compile(r"(?<![a-z0-9])vp9(?![a-z0-9])", re.I),
    # HDR & bit depth
    "hdr:DV": re.compile(r"(?<![a-z0-9])(?:dovi|dolby[\s._-]?vision|dv)(?![a-z0-9])", re.I),
    "hdr:HDR10+": re.compile(r"(?<![a-z0-9])hdr10\+(?![a-z0-9])", re.I),
    "hdr:HDR10": re.compile(r"(?<![a-z0-9])hdr10(?!\+)(?![a-z0-9])", re.I),
    "hdr:HDR": re.compile(r"(?<![a-z0-9])hdr(?![a-z0-9+])", re.I),
    "bit:10bit": re.compile(r"(?<![a-z0-9])(?:10[\s._-]?bits?|10b)(?![a-z0-9])", re.I),
    # Audio
    "audio:TrueHD": re.compile(r"(?<![a-z0-9])true[\s._-]?hd(?![a-z0-9])", re.I),
    "audio:Atmos": re.compile(r"(?<![a-z0-9])atmos(?![a-z0-9])", re.I),
    "audio:DTS-HD MA": re.compile(r"(?<![a-z0-9])dts[\s._-]?hd(?:[\s._-]?ma)?(?![a-z0-9])", re.I),
    "audio:DTS": re.compile(r"(?<![a-z0-9])dts(?![\s._-]?hd)(?![a-z0-9])", re.I),
    "audio:DDP5.1": re.compile(r"(?<![a-z0-9])(?:ddp|dd\+|e-?ac-?3)[\s._-]?5\.1(?![a-z0-9])", re.I),
    "audio:EAC3": re.compile(r"(?<![a-z0-9])(?:e-?ac-?3|ddp|dd\+)(?![a-z0-9])", re.I),
    "audio:AC3": re.compile(r"(?<![a-z0-9])(?:ac-?3|dd[\s._-]?5\.1|dd5\.1)(?![a-z0-9])", re.I),
    "audio:AAC": re.compile(r"(?<![a-z0-9])aac(?:[\s._-]?(?:2\.0|5\.1|7\.1))?(?![a-z0-9])", re.I),
    "audio:Opus": re.compile(r"(?<![a-z0-9])opus(?![a-z0-9])", re.I),
    "audio:FLAC": re.compile(r"(?<![a-z0-9])flac(?![a-z0-9])", re.I),
    "audio:MP3": re.compile(r"(?<![a-z0-9])mp3(?![a-z0-9])", re.I),
    # Editions / cuts / flags
    "ed:Extended": re.compile(
        r"(?<![a-z0-9])(?:extended|v\.?[\s._-]?ext(?:endida)?|versi[oó]n[\s._-]?extendida|edici[oó]n[\s._-]?extendida)(?![a-z0-9])",
        re.I,
    ),
    "ed:Unrated": re.compile(r"(?<![a-z0-9])unrated(?![a-z0-9])", re.I),
    "ed:Directors Cut": re.compile(
        r"(?<![a-z0-9])(?:director.?s[\s._-]?cut|montaje[\s._-]?del[\s._-]?director)(?![a-z0-9])",
        re.I,
    ),
    "ed:Final Cut": re.compile(r"(?<![a-z0-9])final[\s._-]?cut(?![a-z0-9])", re.I),
    "ed:Theatrical": re.compile(r"(?<![a-z0-9])theatrical(?![a-z0-9])", re.I),
    "ed:IMAX": re.compile(r"(?<![a-z0-9])imax(?![a-z0-9])", re.I),
    "ed:Remastered": re.compile(r"(?<![a-z0-9])(?:remastered|remasterizada?)(?![a-z0-9])", re.I),
    "ed:Uncut": re.compile(r"(?<![a-z0-9])uncut(?![a-z0-9])", re.I),
    "ed:Open Matte": re.compile(r"(?<![a-z0-9])open[\s._-]?matte(?![a-z0-9])", re.I),
    "ed:3D": re.compile(r"(?<![a-z0-9])(?:3d|h?sbs)(?![a-z0-9])", re.I),
    "flag:PROPER": re.compile(r"(?<![a-z0-9])proper(?![a-z0-9])", re.I),
    "flag:REPACK": re.compile(r"(?<![a-z0-9])repack(?![a-z0-9])", re.I),
    "flag:Hybrid": re.compile(r"(?<![a-z0-9])hybrid(?![a-z0-9])", re.I),
    # Streaming services (context-aware for short tokens MA)
    "svc:AMZN": re.compile(r"(?<![a-z0-9])amzn(?![a-z0-9])", re.I),
    "svc:NF": re.compile(r"(?<![a-z0-9])(?:nf|netflix)(?![a-z0-9])", re.I),
    "svc:DSNP": re.compile(r"(?<![a-z0-9])(?:dsnp|disney\+)(?![a-z0-9])", re.I),
    "svc:HMAX": re.compile(r"(?<![a-z0-9])hmax(?![a-z0-9])", re.I),
    "svc:ATVP": re.compile(r"(?<![a-z0-9])atvp(?![a-z0-9])", re.I),
    "svc:PMTP": re.compile(r"(?<![a-z0-9])pmtp(?![a-z0-9])", re.I),
    "svc:HULU": re.compile(r"(?<![a-z0-9])hulu(?![a-z0-9])", re.I),
    "svc:MA": re.compile(r"(?<![a-z0-9])MA[\s._-]WEB(?![a-z0-9])"),
    # Spanish trackers / communities
    "trk:HispaShare": re.compile(r"hispashare", re.I),
    "trk:Hispamula": re.compile(r"hispamula", re.I),
    "trk:GrupoTS": re.compile(r"grupo[\s._-]?ts(?![a-z0-9])", re.I),
    "trk:GrupoHDS": re.compile(r"grupo[\s._-]?hds(?![a-z0-9])", re.I),
    "trk:TusSeries": re.compile(r"tusseries", re.I),
    "trk:HD-Spain": re.compile(r"hd[\s._-]?spain", re.I),
}

# Words/tokens that MUST NEVER be extracted as a ripper / release group
NON_RIPPER_WORDS = {
    "mkv", "mp4", "avi", "m4v", "ts", "m2ts", "mov", "wmv", "mpg", "mpeg", "webm", "flv", "ogm", "divx",
    "x264", "x265", "h264", "h265", "h.264", "h.265", "hevc", "avc", "av1", "xvid", "vp9", "vc1", "vc-1",
    "ac3", "eac3", "e-ac3", "aac", "dts", "dts-hd", "ma", "truehd", "atmos", "opus", "flac", "mp3", "dd5.1", "ddp5.1", "ddp",
    "2160p", "1080p", "1080i", "m1080p", "720p", "m720p", "576p", "480p", "4k", "uhd", "hd", "sd", "fullhd", "microhd", "micro4k",
    "bluray", "blu-ray", "bdrip", "brrip", "bdremux", "remux", "web-dl", "webdl", "webrip", "web", "hdtv", "dvdrip", "dvd",
    "dvdscr", "hdrip", "tvrip", "satrip", "dvb", "dvbrip", "cam", "screener", "telesync", "vhs", "rip", "dl", "ray",
    "hdr", "hdr10", "hdr10+", "dv", "dovi", "10bit", "10bits", "10b", "8bit", "bit", "bits",
    "spanish", "espanol", "español", "castellano", "cast", "esp", "spa", "es", "latino", "lat", "latam",
    "english", "ingles", "inglés", "eng", "en", "englishsub", "spanishsub", "spasub", "engsub", "itasub",
    "italian", "italiano", "ita", "french", "frances", "francés", "truefrench", "vff", "vfq", "fre", "fra", "fr",
    "german", "aleman", "alemán", "deutsch", "ger", "deu", "de", "japanese", "japones", "jpn", "korean", "kor",
    "russian", "rus", "portuguese", "por", "polish", "pol", "catalan", "cat", "chinese", "chi",
    "dual", "multi", "multisub", "multisubs", "vose", "vos", "vo", "sub", "subs", "subtitulado", "subtitulada", "subtitled", "forced",
    "extended", "extendida", "unrated", "remastered", "remasterizada", "imax", "uncut", "repack", "proper", "hybrid", "theatrical",
    "final", "cut", "director", "directors", "version", "edicion", "completa", "complete", "temporada", "season", "capitulo", "cap",
    "part", "parte", "vol", "cd1", "cd2", "disc1", "disc2", "sample", "trailer", "extras", "bonus",
    "amzn", "nf", "netflix", "dsnp", "hmax", "atvp", "pmtp", "hulu", "cr", "sky",
    "favor", "the", "and", "del", "las", "los", "una", "uno", "con", "sin", "para", "por", "by", "from", "with", "into",
    "man", "men", "war", "wars", "day", "night", "life", "love", "time", "world", "city", "dead", "dark", "star", "one", "two",
    "emule-qt.org", "emule", "kad", "torrent", "usenet", "new", "old", "hq", "lq", "mp4", "mkv", "avi",
    "5.1", "7.1", "2.0", "2.1", "6ch", "2ch", "10", "3d", "sbs", "hsbs",
}

_DATE_LIKE_RX = re.compile(r"^(?:\d{2,8}|\d{1,2}(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\d{2,4}|\d{4}-\d{2}-\d{2}|v\d+)$", re.I)
_STRIP_EXT_RX = re.compile(
    r"(?:\.(?:mkv|mp4|avi|m4v|ts|m2ts|wmv|mov|mpg|mpeg|divx|ogm|webm|flv|vob|rmvb|zip|rar|7z|srt|ass|ssa|sub|sup|nfo|torrent|exe|iso|scr|part|jpg|jpeg|png))+$",
    re.I,
)
_DOMAIN_SITE_RX = re.compile(r"^(?:www\.)?[a-z0-9-]+\.(?:com|net|org|es|ru|gs|to|me|tv|cc|io|info|biz|eu|it|fr|de|blue|ws|gg|xyz|club|top|site|online|pro|pl)$", re.I)

# Known trailing bare rippers that appear without '-' or 'by' in real eD2k titles
KNOWN_BARE_RIPPERS = {
    "licdom", "crusaders", "morpheus", "mircrew", "hditaly", "nahom", "novarip", "sharerip",
    "grupots", "grupohds", "grupohd", "hispashare", "hispamula", "tusseries", "hdteam",
    "juanpaleo", "sparks", "geckos", "framestor", "galaxytv", "galaxyrg", "rarbg", "psa", "qxr", "tigole",
    "yts", "yts.am", "yts.mx", "yts.lt", "av1d", "rav1ne", "dav1nci", "ntb", "flux", "ion10", "ethel", "wiki",
    "me7alh", "triade", "illicit", "mem.gp", "ade.crew", "pir8", "ubi", "wrm", "bjl", "v3sp4ev3r",
}

# Context markers proving a filename has technical release metadata before a '-Group' suffix
_TECH_CONTEXT_RX = re.compile(
    r"(?:2160p|1080p|720p|480p|576p|4k|uhd|bluray|blu-?ray|bdrip|brrip|remux|web-?dl|webrip|web|hdtv|dvdrip|hdrip|tvrip|"
    r"x264|x265|h\.?264|h\.?265|hevc|avc|av1|xvid|divx|ac3|eac3|aac|dts|opus|flac|mp3|truehd|atmos|ddp|10bit|hdr|dv)",
    re.I,
)


def extract_attr_labels(release_name: str) -> list[str]:
    """Return sorted list of canonical ATTR_LABELS present in `release_name`."""
    found = []
    for label in ATTR_LABELS:
        rx = _ATTR_PATTERNS[label]
        if rx.search(release_name):
            found.append(label)
    # Deduplicate redundant pairs when a more specific tag is already present
    s = set(found)
    if "hdr:HDR10+" in s:
        s.discard("hdr:HDR")
    if "hdr:HDR10" in s:
        s.discard("hdr:HDR")
    if "audio:DDP5.1" in s:
        s.discard("audio:EAC3")
    if "codec:x265" in s and "codec:H.265" in s:
        # Keep x265 if both x265 and HEVC appear (e.g. "HEVC x265")
        s.discard("codec:H.265")
    if "codec:x264" in s and "codec:H.264" in s:
        s.discard("codec:H.264")
    # Guard against "DV" matching "DVD" or French/Spanish initials without HDR/2160p/x265/HEVC/AV1 context
    if "hdr:DV" in s:
        has_dovi = bool(re.search(r"dovi|dolby[\s._-]?vision", release_name, re.I))
        has_4k_hdr = bool(re.search(r"2160p|4k|uhd|hdr|hevc|x265|h\.?265|av1|remux|10[\s._-]?bit", release_name, re.I))
        if not (has_dovi or has_4k_hdr):
            s.discard("hdr:DV")
    # Guard against "3D" matching random non-3D strings like "mp3d" (already bounded, also avoid "3d" inside words)
    return [a for a in ATTR_LABELS if a in s]


def attr_vector(release_name: str) -> list[float]:
    present = set(extract_attr_labels(release_name))
    return [1.0 if a in present else 0.0 for a in ATTR_LABELS]


def _is_valid_ripper(tok: str) -> bool:
    t = tok.strip(" ._-[](){}")
    if len(t) < 2 or len(t) > 22:
        return False
    low = t.lower()
    if low in NON_RIPPER_WORDS:
        return False
    # Reject compound tech/lang suffixes like `EAC3.AC3`, `AC3.DTS`, `ENG.SUB`, `DTS.mkv`
    parts = [p for p in re.split(r"[._-]+", low) if p]
    if parts and all(p in NON_RIPPER_WORDS or _DATE_LIKE_RX.match(p) for p in parts):
        return False
    if _DATE_LIKE_RX.match(low):
        return False
    if _DOMAIN_SITE_RX.match(low) and not low.startswith(("yts.", "hispashare.", "hispamula.", "tusseries.", "grupots.")):
        return False
    if re.fullmatch(r"\d+(?:\.\d+)?(?:mb|gb|kbps|mbps|min|fps)?", low):
        return False
    # Reject purely numeric or punctuation
    if not re.search(r"[a-zA-Z]", t):
        return False
    # Reject episode markers like S01E01, 1x02, Cap.101
    if re.fullmatch(r"s\d{1,2}e\d{1,3}|\d{1,2}x\d{1,3}|t\d{1,2}", low):
        return False
    return True


def _clean_tracker_domain(tok: str) -> str:
    low = tok.lower()
    if low.startswith("hispashare"):
        return "HispaShare"
    if low.startswith("hispamula"):
        return "Hispamula"
    if low.startswith("tusseries"):
        return "TusSeries"
    if low.startswith("grupots"):
        return "GrupoTS"
    if low.startswith("grupohds"):
        return "GrupoHDS"
    return tok


def extract_ripper_span(release_name: str):
    """Extract (start_char, end_char, ripper_name) from `release_name` or None.

    Priority:
      1. Explicit `by <Ripper>` / `by.<Ripper>` / `-By <Ripper>-` / `[by <Ripper>]`
      2. Classic trailing scene/P2P `-Group` or `-[Group]` after technical tags
      3. Trailing known bare ripper (e.g. `... sub ita eng Licdom`, `... Bdrip Crusaders`)
      4. Known bracketed community/group (`[GrupoTS]`, `(HispaShare)`, `[GrupoHDS]`, `[TusSeries-MisteryRip]`)
    """
    if not release_name:
        return None
    # Strip trailing file extension only for matching boundaries (character indices stay identical!)
    m_ext = _STRIP_EXT_RX.search(release_name)
    stem = release_name[: m_ext.start()] if m_ext else release_name
    stem_r = stem.rstrip()

    # 1. Explicit `by <Ripper>` (e.g., `by.Legan`, `by.rubesp`, `-By ProdigyO-`, `[by jesuscas]`, `by.CHINAKO.(hispashare)`)
    # Require technical context in the title so we don't match "Stand by Me" or "Directed by Nolan"
    if _TECH_CONTEXT_RX.search(stem_r):
        by_matches = list(re.finditer(r"(?<![a-z0-9])by[\s._-]+([A-Za-z0-9][A-Za-z0-9_]{1,20})(?=$|[\s._\-\]\)\(\[,])", stem_r, re.I))
        for m in reversed(by_matches):
            cand = m.group(1)
            if _is_valid_ripper(cand):
                return m.start(1), m.end(1), cand

    # 2. Scene/P2P trailing `-Group` or `-[Group]` (optionally followed by trailing site tag like `.[tvu.org.ru]` or `.mkv`)
    if _TECH_CONTEXT_RX.search(stem_r):
        # Allow stripping trailing [site.tld] or (hispashare) when locating the -Group right before it
        work = re.sub(r"(?:[\s.]*[\[\(](?:www\.)?[a-z0-9-]+\.[a-z]{2,4}[\]\)])+$", "", stem_r, flags=re.I).rstrip()
        work = re.sub(r"[\s.]*[\(\[](?:hispashare|hispamula|tusseries|grupots|grupohds)(?:\.[a-z]{2,4})?[\)\]]$", "", work, flags=re.I).rstrip()

        # Case 2a: `-[YTS.AM]` or `-[RAV1NE]` or `[AV1D]` at end
        m_br = re.search(r"-[\[({]([A-Za-z0-9][A-Za-z0-9._]{1,18})[\])}]$", work)
        if m_br and _is_valid_ripper(m_br.group(1)):
            return m_br.start(1), m_br.end(1), m_br.group(1)

        # Case 2b: `-BEN.THE.MEN` / `-MeM.GP` / `-ADE.CreW` / `-HD4ME` / `-SPARKS` / `-AV1D`
        m_dash = re.search(r"-([A-Za-z0-9][A-Za-z0-9_.]{1,18})$", work)
        if m_dash:
            cand = m_dash.group(1).strip(".")
            # Don't match hyphenated compound codecs/langs like `DTS-HD`, `ITA-ENG`, `WEB-DL`, `Blu-Ray`, `10-bit`, `E-AC3`
            prefix_word = work[: m_dash.start()].rsplit(".", 1)[-1].rsplit(" ", 1)[-1].lower()
            if prefix_word not in ("web", "blu", "dts", "e", "ac", "10", "h", "vc", "mpeg", "ita", "eng", "spa", "esp", "fre", "ger", "sub", "subs", "multi", "dual", "dd"):
                if _is_valid_ripper(cand):
                    # Adjust end if trailing dot stripped
                    s0 = m_dash.start(1)
                    e0 = s0 + len(cand)
                    return s0, e0, cand

        # Case 2c: Trailing bracketed group like `[RAV1NE]`, `[AV1D]`, `[GrupoTS]`, `[PSA]`
        m_end_br = re.search(r"[\[\(]([A-Za-z0-9][A-Za-z0-9._-]{1,20})[\]\)]$", work)
        if m_end_br:
            cand = m_end_br.group(1).strip("._-")
            if cand.lower() in KNOWN_BARE_RIPPERS or (
                re.fullmatch(r"[A-Za-z0-9]{3,16}", cand)
                and _is_valid_ripper(cand)
                and not re.search(r"^\d+$", cand)
                and any(c.isupper() for c in cand)
                and (any(c.isdigit() for c in cand) or cand.isupper())
            ):
                if _is_valid_ripper(cand):
                    s0 = m_end_br.start(1)
                    return s0, s0 + len(cand), _clean_tracker_domain(cand)

    # 3. Trailing known bare ripper (e.g., `... sub ita eng Licdom`, `... Bdrip Crusaders`, `... WebRip juanpaleo`)
    m_bare = re.search(r"(?:^|[\s._\-\[\(])([A-Za-z0-9][A-Za-z0-9._]{2,18})[\]\)]*$", stem_r)
    if m_bare and m_bare.group(1).lower() in KNOWN_BARE_RIPPERS:
        cand = m_bare.group(1)
        return m_bare.start(1), m_bare.end(1), _clean_tracker_domain(cand)

    # 4. Known community/tracker anywhere in brackets (e.g., `[GrupoTS]`, `(HispaShare)`, `[GrupoHDS]`, `[TusSeries]`)
    for m_tr in re.finditer(
        r"[\[\(](?:www\.)?(hispashare|hispamula|grupots|grupohds|tusseries|hd-?spain|mircrew|morpheus|sharerip|hdteam|grupohd)(?:\.[a-z]{2,4})?[\]\)]",
        stem_r,
        re.I,
    ):
        cand = m_tr.group(1)
        return m_tr.start(1), m_tr.end(1), _clean_tracker_domain(cand)

    return None


if __name__ == "__main__":
    samples = [
        "Deadpool.2.2018.UNRATED.ITA-ENG.BRRip.720p.x264-HD4ME.mkv",
        "Deadpool.2.2018.720p.WEBRip.x264-[YTS.AM].mp4",
        "Deadpool.2.2018.Ita.Eng.Ac3.Unrated.1080P.Bluray.X264-04NOV2019.mkv",
        "Soy Leyenda (2007) [(V. Ext.+Final Alternativo) m1080p h264 AC3 5.1 Spa Eng Fre +Sub -By ProdigyO-].mkv",
        "La.Casa.Del.Dragon.1x01.Los.Herederos.del.Dragon.(Spanish.English.Subs).Micro4K.2160p.HDR10.DV.10Bits.x265-AC3.by.CHINAKO.(hispashare).mkv",
        "El.Laberinto.Del.Fauno.(PROPER).(2006).(Spanish.SpanishSub.EnglishSub).UHD.2160p.DV.HDR10.HEVC.10b-AC3.By.Santos.(Hispamula).mkv",
        "Deadpool (2016) 2160p H265 10 bit DV HDR10+ ita eng AC3 5.1 sub ita eng Licdom.mkv",
        "Puss.in.Boots.The.Last.Wish.2022.2160p.MA.WEB-DL.DDP5.1.Atmos.DV.HDR10.H.265-CM.mkv",
        "Incredibles 2 (2018) {tmdb-260513} [Bluray-1080p][HDR10][Opus 2.0][AV1]-AV1D.mkv",
        "Star.Wars.Tales.Of.The.Empire.S01E01.2160p.DSNP.WEB-DL.DV.HDR.DDP5.1.H265.MP4-BEN.THE.MEN.mp4",
        "01b - Deadpool 2 - 2018 - 134 Min - Aac Ita, Ac3 Eng, Sub Ita-Eng - Bdrip Crusaders.avi",
        "Breaking.Bad.2x06.Peekaboo.(Spanish.English.Subs).HD.1080p.HEVC-AAC.by.Geot.mkv",
        "Deadpool 2 (2018) [dual DTS EAC3 BDrip 1080p AV1 2500kbps].mkv",
        "Spider-Man.2002.1080p.BluRay.x264-Englishsub.mkv",
    ]
    for s in samples:
        print(s)
        print("  attrs :", extract_attr_labels(s))
        print("  ripper:", extract_ripper_span(s))

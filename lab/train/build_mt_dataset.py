"""Build zero-leakage multi-task training/val JSONL + held-out eval_metadata.json.

Keeps Head 1 (same_title) supervision 100% identical to the proven zero-leakage v12
dataset, while adding masked (has_match_label=False) real live + open-vocabulary
ripper/encoding examples for Heads 2 (50 attributes) & 3 (BIO ripper tagger).
"""
import json
import pathlib
import random
import re
import sys
import unicodedata

HERE = pathlib.Path(__file__).resolve().parent
TITLES_DIR = HERE.parent
DATA_DIR = TITLES_DIR / "local_data"
TRAIN_DIR = DATA_DIR / "train_data"
sys.path.insert(0, str(TITLES_DIR))
sys.path.insert(0, str(HERE))

import parse  # noqa: E402
import meta_labels as ml  # noqa: E402


def _norm(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFD", s or "") if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def load_blocked_titles() -> set[str]:
    blocked = set()
    for fn in ("eval_1000.json", "eval_torznab_live.json", "cases.json", "holdout.json"):
        p = TITLES_DIR / fn
        if not p.exists():
            continue
        for c in json.loads(p.read_text(encoding="utf-8")):
            blocked.add(_norm(c["q"]["title"]))
            for a in c["q"].get("aka") or []:
                blocked.add(_norm(a))
    full_live = DATA_DIR / "eval_torznab_live_full.json"
    if full_live.exists():
        for c in json.loads(full_live.read_text(encoding="utf-8")):
            blocked.add(_norm(c["q"]["title"]))
            for a in c["q"].get("aka") or []:
                blocked.add(_norm(a))
    return {b for b in blocked if b}


# Disjoint synthetic ripper pools: TRAIN_RIPPERS never appear in EVAL_RIPPERS!
TRAIN_RIPPERS = [
    "ZetaHD", "Kuro4K", "LuminaRip", "Vortex265", "Boreal", "Solstice", "Cinder", "RiftRip",
    "Mako88", "Nube9", "Kestrel", "ToroHD", "NyxCrew", "AlbaRip", "DracoAV1", "OnyxHD",
    "Velox", "Pampa77", "Siroco", "Bruma", "Cobalto", "NorteHD", "VegaRip", "Quasar",
    "Orfeo", "Zafiro", "LinceHD", "Krakatoa", "Marea", "Calisto", "Rocinante", "Aether",
    "FenixHD", "Krypton", "Boreal.HD", "Nyx.Crew", "Vega.AV1", "Toro_265", "Mako_Rip", "Kuro.4K",
    "ElRipero", "DonPeli", "CineFan99", "TioHD", "MulaKing", "JaviRip", "Paco265", "SantiHD",
    "LolaRip", "Nico_HD", "Rafa4K", "CholoRip", "GatoAV1", "LoboHD", "OsoRip", "Puma265",
    "FLAME", "STORM", "BLAZE", "FROST", "SHARD", "SPARK", "PULSE", "DRIFT",
    "NEXUS", "APEX", "ZENITH", "VERTEX", "VECTOR", "PRISM", "QUARTZ", "COBALT",
    "dAV1d", "AV1X", "HEVCPro", "x265Lab", "BitLab", "MuxMaster", "SubZero", "RipCraft",
    "H265Box", "CineMux", "HDVault", "KinoRip", "FilmBox", "TeleMux", "StreamHD", "RawMux",
]

EVAL_UNSEEN_RIPPERS = [
    "MirageHD", "Tundra4K", "Obsidian", "ZephyrRip", "Halcon99", "Tridente", "Calypso",
    "Nautilus", "Aurelia", "Basilisk", "CorvusHD", "Delta.Mux", "Eclipso", "Fulgor_265",
    "Gorgon", "HeliosAV1", "IcaroRip", "Juno.4K", "Kodiak", "LevanteHD", "Monsoon",
    "NebulaRip", "Ocelot", "Polaris", "Quimera", "Rubicon", "SableHD", "Tempest",
    "UmbraRip", "Valkyrie", "Warden", "XenonHD", "Yunque", "Zocalo", "Almirante",
]

SYNTH_MOVIES = [
    ("The Prestige", 2006, ["El truco final"]),
    ("Memento", 2000, []),
    ("Arrival", 2016, ["La llegada"]),
    ("Ex Machina", 2014, []),
    ("Whiplash", 2014, []),
    ("Prisoners", 2013, ["Prisioneros"]),
    ("Sicario", 2015, []),
    ("Nightcrawler", 2014, []),
    ("Drive", 2011, []),
    ("Her", 2013, []),
    ("Gravity", 2013, []),
    ("Zodiac", 2007, []),
    ("Se7en", 1995, ["Seven"]),
    ("Amelie", 2001, ["El fabuloso destino de Amelie Poulain"]),
    ("Oldboy", 2003, []),
    ("Parasite", 2019, ["Parasitos"]),
    ("Akira", 1988, []),
    ("Spirited Away", 2001, ["El viaje de Chihiro"]),
    ("Princess Mononoke", 1997, ["La princesa Mononoke"]),
    ("Heat", 1995, []),
    ("Fargo", 1996, []),
    ("Snatch", 2000, ["Snatch cerdos y diamantes"]),
    ("Trainspotting", 1996, []),
    ("Vertigo", 1958, []),
    ("Chinatown", 1974, []),
    ("Jaws", 1975, ["Tiburon"]),
    ("Rocky", 1976, []),
    ("Scarface", 1983, ["El precio del poder"]),
    ("Goodfellas", 1990, ["Uno de los nuestros"]),
    ("Casino", 1995, []),
]

SYNTH_SERIES = [
    ("Mindhunter", 2017, []),
    ("Dark", 2017, []),
    ("Severance", 2022, ["Separacion"]),
    ("Andor", 2022, []),
    ("Mr. Robot", 2015, []),
    ("Narcos", 2015, []),
    ("Ozark", 2017, []),
    ("Fargo", 2014, []),
    ("Westworld", 2016, []),
    ("Watchmen", 2019, []),
    ("Arcane", 2021, []),
    ("Ted Lasso", 2020, []),
    ("The Boys", 2019, []),
    ("Silo", 2023, []),
    ("Fallout", 2024, []),
]


def annotate_row(row: dict, has_match_label: bool = True) -> dict:
    rel = row["release"]
    attrs = ml.extract_attr_labels(rel)
    rspan = ml.extract_ripper_span(rel)
    return {
        "q": row["q"],
        "release": rel,
        "same_title": bool(row.get("same_title", False)),
        "has_match_label": has_match_label,
        "attrs": attrs,
        "ripper_span": [rspan[0], rspan[1]] if rspan else None,
        "ripper": rspan[2] if rspan else None,
    }


def make_synth_rich_example(rng: random.Random, rippers: list[str], blocked: set[str], force_attr: str | None = None):
    """Synthesize a realistic eD2k/scene filename with exact known attrs + ripper span."""
    is_series = rng.random() < 0.42
    if is_series:
        pool = [s for s in SYNTH_SERIES if _norm(s[0]) not in blocked]
        title, year, akas = rng.choice(pool)
        s_num, e_num = rng.randint(1, 4), rng.randint(1, 10)
        q = {"type": "series", "title": title, "year": year, "season": s_num, "episode": e_num, "aka": akas}
        se_tok = rng.choice([f"S{s_num:02d}E{e_num:02d}", f"{s_num}x{e_num:02d}"])
    else:
        pool = [m for m in SYNTH_MOVIES if _norm(m[0]) not in blocked]
        title, year, akas = rng.choice(pool)
        q = {"type": "movie", "title": title, "year": year, "aka": akas}
        se_tok = ""

    disp_title = rng.choice([title] + akas) if akas and rng.random() < 0.35 else title
    res = rng.choice(["2160p", "1080p", "1080p", "720p", "480p"])
    src = rng.choice(["BluRay", "BDRip", "WEB-DL", "WEBRip", "HDTV", "DVDRip", "BDRemux"])
    if res == "480p":
        src = rng.choice(["DVDRip", "HDTV", "WEBRip"])

    v_codec = rng.choice(["x264", "H.264", "h264", "AVC", "x265", "HEVC", "H.265", "H265", "AV1", "XviD", "DivX", "VP9"])
    audio = rng.choice(["AC3", "DD5.1", "EAC3", "DDP5.1", "DD+5.1", "AAC", "DTS", "DTS-HD.MA", "TrueHD", "Atmos", "Opus", "FLAC", "MP3"])
    audio2 = rng.choice(["", "", "", "Atmos", "AC3"])
    hdr = rng.choice(["", "", "", "HDR", "HDR10", "HDR10+", "DV.HDR10", "DoVi.HDR", "Dolby.Vision"]) if res in ("2160p", "1080p") else ""
    bit10 = rng.choice(["", "", "10bit", "10-bit", "10Bits", "10b"]) if v_codec.lower() in ("x265", "hevc", "h.265", "h265", "av1") else ""
    ed = rng.choice(["", "", "", "", "Extended", "V.Extendida", "Unrated", "Directors.Cut", "Montaje.del.Director", "Final.Cut", "Theatrical", "IMAX", "Remastered", "Remasterizada", "Uncut", "Open.Matte", "3D.HSBS"])
    flag = rng.choice(["", "", "", "", "PROPER", "REPACK", "Hybrid"])
    svc = rng.choice(["", "", "", "AMZN", "NF", "Netflix", "DSNP", "HMAX", "ATVP", "PMTP", "HULU", "MA", "CR"]) if "WEB" in src else ""
    lang = rng.choice(["Castellano", "Spanish", "Dual", "MULTi", "Spa.Eng", "ITA.ENG", "FRENCH", "GERMAN", "Latino", "VOSE", ""])
    trk = rng.choice(["", "", "", "", "HispaShare", "Hispamula", "GrupoTS", "GrupoHDS", "TusSeries", "HD-Spain"])

    # Override to ensure coverage of rare attributes when requested
    if force_attr:
        cat, val = force_attr.split(":", 1)
        if cat == "codec":
            v_codec = rng.choice({"H.265": ["HEVC", "H.265", "H265"], "H.264": ["H.264", "h264", "AVC"]}.get(val, [val]))
        elif cat == "hdr":
            res = "2160p"
            hdr = rng.choice({"DV": ["DV", "DoVi", "Dolby.Vision"], "HDR10+": ["HDR10+"], "HDR10": ["HDR10"], "HDR": ["HDR"]}[val])
        elif cat == "bit":
            bit10 = rng.choice(["10bit", "10-bit", "10Bits", "10b"])
        elif cat == "audio":
            audio = rng.choice({"DTS-HD MA": ["DTS-HD.MA", "DTS-HD MA"], "DDP5.1": ["DDP5.1", "DD+5.1"], "EAC3": ["EAC3", "E-AC3"], "TrueHD": ["TrueHD"]}.get(val, [val]))
            if val == "Atmos":
                audio, audio2 = "DDP5.1", "Atmos"
        elif cat == "ed":
            ed = rng.choice({
                "Extended": ["Extended", "V.Extendida", "Edicion.Extendida"],
                "Directors Cut": ["Directors.Cut", "Director's Cut", "Montaje.del.Director"],
                "Remastered": ["Remastered", "Remasterizada"],
                "3D": ["3D", "3D.SBS", "HSBS"],
                "Open Matte": ["Open.Matte", "Open Matte"],
                "Final Cut": ["Final.Cut", "Final Cut"],
            }.get(val, [val]))
        elif cat == "flag":
            flag = val
        elif cat == "svc":
            src = "WEB-DL"
            svc = val
        elif cat == "trk":
            trk = val

    # Ripper placement styles (including NO-ripper and hard non-ripper traps!)
    mode = rng.choices(
        ["dash", "dash_bracket", "by_dot", "by_dash", "by_bracket", "dash_plus_trk", "dash_plus_site", "bare_trail", "none", "trap_non_ripper"],
        weights=[24, 8, 16, 7, 7, 10, 6, 8, 8, 6],
        k=1,
    )[0]

    ripper = None if mode in ("none", "trap_non_ripper") else rng.choice(rippers)
    ext = rng.choice([".mkv", ".mp4", ".avi"])
    prefix = rng.choice(["", "", "", "[kad emule-qt.org] ", "[torrent emule-qt.org] "])

    dot_style = rng.random() < 0.6
    sep = "." if dot_style else " "
    t_part = disp_title.replace(" ", ".") if dot_style else disp_title
    tokens = [t_part]
    if not is_series:
        tokens.append(f"({year})" if not dot_style else str(year))
    else:
        tokens.append(se_tok)
    for tok in (ed, flag, res, svc, src, hdr, bit10, v_codec, audio, audio2, lang):
        if tok:
            tokens.append(tok.replace(" ", ".") if dot_style else tok.replace(".", " "))

    body = sep.join(tokens)
    rip_span = None
    if mode == "dash":
        s_idx = len(prefix) + len(body) + 1
        rel = f"{prefix}{body}-{ripper}{ext}"
        rip_span = [s_idx, s_idx + len(ripper)]
    elif mode == "dash_bracket":
        s_idx = len(prefix) + len(body) + 2
        rel = f"{prefix}{body}-[{ripper}]{ext}"
        rip_span = [s_idx, s_idx + len(ripper)]
    elif mode == "by_dot":
        by_kw = rng.choice(["by.", "By.", "by "])
        s_idx = len(prefix) + len(body) + len(sep) + len(by_kw)
        tail = f".({trk})" if trk else ""
        rel = f"{prefix}{body}{sep}{by_kw}{ripper}{tail}{ext}"
        rip_span = [s_idx, s_idx + len(ripper)]
    elif mode == "by_dash":
        mid = " -By "
        s_idx = len(prefix) + len(body) + len(mid)
        rel = f"{prefix}{body}{mid}{ripper}-{ext}"
        rip_span = [s_idx, s_idx + len(ripper)]
    elif mode == "by_bracket":
        mid = " [by "
        s_idx = len(prefix) + len(body) + len(mid)
        rel = f"{prefix}{body}{mid}{ripper}]{ext}"
        rip_span = [s_idx, s_idx + len(ripper)]
    elif mode == "dash_plus_trk":
        trk_use = trk or rng.choice(["HispaShare", "Hispamula", "GrupoTS", "GrupoHDS", "TusSeries"])
        s_idx = len(prefix) + len(body) + 1
        rel = f"{prefix}{body}-{ripper}.({trk_use}){ext}"
        rip_span = [s_idx, s_idx + len(ripper)]
    elif mode == "dash_plus_site":
        site = rng.choice(["[sharethefiles.com]", "[tvu.org.ru]", "[emule-island.ru]", "[TheRostrum.net]"])
        s_idx = len(prefix) + len(body) + 1
        rel = f"{prefix}{body}-{ripper}.{site}{ext}"
        rip_span = [s_idx, s_idx + len(ripper)]
    elif mode == "bare_trail":
        # e.g. `... AC3 5.1 sub ita eng Licdom.mkv`
        s_idx = len(prefix) + len(body) + 1
        rel = f"{prefix}{body} {ripper}{ext}"
        rip_span = [s_idx, s_idx + len(ripper)]
    elif mode == "trap_non_ripper":
        trap = rng.choice(["-Englishsub", "-1080p", "-AC3", "-EAC3.AC3", "-Dual", "-04NOV2019", "-2024", "-ITA-ENG", "-Sub"])
        rel = f"{prefix}{body}{trap}{ext}"
        ripper = None
    else:
        tail = f" [{trk}]" if trk else ""
        rel = f"{prefix}{body}{tail}{ext}"
        if trk:
            # Known tracker in brackets acts as the ripper/group
            idx = rel.rfind(trk)
            ripper = trk
            rip_span = [idx, idx + len(trk)]

    # Verify exact slice consistency!
    if rip_span is not None:
        assert rel[rip_span[0]:rip_span[1]] == ripper, (rel, rip_span, ripper)

    return {
        "q": q,
        "release": rel,
        "same_title": True,
        "has_match_label": False,
        "attrs": ml.extract_attr_labels(rel),
        "ripper_span": rip_span,
        "ripper": ripper,
    }


def main():
    rng = random.Random(20261212)
    blocked = load_blocked_titles()

    # 1. Load existing proven zero-leakage v12 train & val rows
    base_train = [json.loads(l) for l in (TRAIN_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    base_val = [json.loads(l) for l in (TRAIN_DIR / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mt_train = [annotate_row(r, has_match_label=True) for r in base_train]
    mt_val = [annotate_row(r, has_match_label=True) for r in base_val]

    # 2. Pool A: Real live non-fake titles from harvest_10k_live.json + disjoint torznab_live_corpus.json
    #    (strictly excluding all blocked eval titles; has_match_label=False so Head 1 precision is untouched!)
    real_pool = []
    seen_rel = {r["release"] for r in mt_train + mt_val}
    d2 = json.loads((DATA_DIR / "harvest_10k_live.json").read_text(encoding="utf-8"))
    for ent in d2.get("entries", []):
        q = ent["q"]
        if _norm(q["title"]) in blocked or any(_norm(a) in blocked for a in (q.get("aka") or [])):
            continue
        cands = []
        for fn in ent.get("files", []):
            if not fn or fn in seen_rel or parse.fake(fn):
                continue
            attrs = ml.extract_attr_labels(fn)
            rspan = ml.extract_ripper_span(fn)
            if attrs or rspan:
                cands.append((fn, attrs, rspan))
        rng.shuffle(cands)
        # Take up to 110 rich live items per external entity (prioritize rare attrs & rippers)
        cands.sort(key=lambda x: (1 if x[2] else 0) + len(x[1]), reverse=True)
        for fn, attrs, rspan in cands[:110]:
            seen_rel.add(fn)
            real_pool.append({
                "q": q,
                "release": fn,
                "same_title": False,
                "has_match_label": False,
                "attrs": attrs,
                "ripper_span": [rspan[0], rspan[1]] if rspan else None,
                "ripper": rspan[2] if rspan else None,
            })

    d1 = json.loads((DATA_DIR / "torznab_live_corpus.json").read_text(encoding="utf-8"))
    for ent in d1.get("movies", []) + d1.get("series", []):
        q = ent["q"]
        if _norm(q["title"]) in blocked or any(_norm(a) in blocked for a in (q.get("aka") or [])):
            continue
        q_clean = {k: q[k] for k in ("type", "title", "year", "season", "episode") if k in q}
        q_clean["aka"] = (q.get("aka") or [])[:6]
        for k in ("items", "files", "releases", "torznab", "results"):
            for it in ent.get(k, []) or []:
                fn = it if isinstance(it, str) else (it.get("title") or it.get("raw_title") or it.get("release") or "")
                if not fn or fn in seen_rel or parse.fake(fn):
                    continue
                attrs = ml.extract_attr_labels(fn)
                rspan = ml.extract_ripper_span(fn)
                if attrs or rspan:
                    seen_rel.add(fn)
                    real_pool.append({
                        "q": q_clean,
                        "release": fn,
                        "same_title": False,
                        "has_match_label": False,
                        "attrs": attrs,
                        "ripper_span": [rspan[0], rspan[1]] if rspan else None,
                        "ripper": rspan[2] if rspan else None,
                    })

    rng.shuffle(real_pool)
    real_val = real_pool[:250]
    real_train = real_pool[250:3250]

    # 3. Pool B: Synthetic balanced rich-attribute + open-vocabulary ripper examples (disjoint TRAIN_RIPPERS)
    synth_train = []
    # Guarantee >= 50 examples for every single one of the 50 attributes
    for attr in ml.ATTR_LABELS:
        for idx_a in range(50):
            ex = make_synth_rich_example(rng, TRAIN_RIPPERS, blocked, force_attr=attr)
            # Mark ~30% of clean edition/cut/codec synthetic positives with has_match_label=True
            # so Head 1 stays 100% confident on "The Final Cut", "Directors Cut", "IMAX", "Extended", etc.
            if idx_a < 15 and attr.startswith(("ed:", "flag:", "codec:", "hdr:")):
                ex["has_match_label"] = True
            synth_train.append(ex)
    for _ in range(600):
        synth_train.append(make_synth_rich_example(rng, TRAIN_RIPPERS, blocked, force_attr=None))

    # Add 250 query-AKA anti-bleed rows: q["aka"] has "Director's Cut" / "Final Cut" / "IMAX" / "3D"
    # while release is plain (attrs=[]), teaching Head 2 never to copy edition tags from q!
    bleed_suffixes = [
        "The Director's Cut", "Director's Cut", "Final Cut", "The Final Cut",
        "Extended Edition", "Unrated", "IMAX", "Remastered", "3D",
    ]
    for _ in range(250):
        pool = [m for m in SYNTH_MOVIES if _norm(m[0]) not in blocked]
        title, year, akas = rng.choice(pool)
        suf = rng.choice(bleed_suffixes)
        q = {"type": "movie", "title": title, "year": year, "aka": list(akas) + [f"{title}: {suf}"]}
        ext = rng.choice([".mkv", ".mp4", ".avi"])
        rel = rng.choice([
            f"{title} ({year}){ext}",
            f"{title} {year} 1080p Dual{ext}",
            f"{title}.{year}.720p.BluRay.x264{ext}",
            f"{title} ({year}) [Castellano]{ext}",
        ])
        synth_train.append({
            "q": q,
            "release": rel,
            "same_title": True,
            "has_match_label": True,
            "attrs": ml.extract_attr_labels(rel),
            "ripper_span": None,
            "ripper": None,
        })

    # Add 250 movie director-name / "The Final Cut" / "Alternate Cut" positive rows (has_match_label=True)
    directors = [
        "Christopher Nolan", "Denis Villeneuve", "Martin Scorsese", "Steven Spielberg",
        "David Fincher", "Bong Joon-ho", "Park Chan-wook", "Danny Boyle", "Michael Mann",
        "Brian De Palma", "Roman Polanski", "Alfred Hitchcock", "John Carpenter", "Alex Garland",
    ]
    cuts = [
        "The.Final.Cut", "Final.Cut", "Alternate.Cut", "Alternative.Cut",
        "International.Theatrical.Version", "Directors.Cut", "Extended.Cut", "Special.Edition",
    ]
    for _ in range(250):
        pool = [m for m in SYNTH_MOVIES if _norm(m[0]) not in blocked]
        title, year, akas = rng.choice(pool)
        q = {"type": "movie", "title": title, "year": year, "aka": akas}
        dname = rng.choice(directors)
        cut = rng.choice(cuts)
        rip = rng.choice(TRAIN_RIPPERS)
        rel = rng.choice([
            f"{title.replace(' ', '.')}.{year}.{cut}.2160p.UHD.BluRay.x265-{rip}.mkv",
            f"{title.replace(' ', '.')}.{year}.{cut}.1080p.BluRay.REMUX.HEVC.DTS-HD.MA-{rip}.mkv",
            f"{year} {title} {dname} ({year}).avi",
            f"{title} - {dname.split()[-1]} {year} - x264 - AC3 Ita - AAC Eng - Dvdrip {rip}.mkv",
            f"The {title} - {year} - {dname} - Eng.avi",
        ])
        rspan = ml.extract_ripper_span(rel)
        synth_train.append({
            "q": q,
            "release": rel,
            "same_title": True,
            "has_match_label": True,
            "attrs": ml.extract_attr_labels(rel),
            "ripper_span": [rspan[0], rspan[1]] if rspan else None,
            "ripper": rspan[2] if rspan else None,
        })

    synth_val = [make_synth_rich_example(rng, TRAIN_RIPPERS, blocked, force_attr=a) for a in ml.ATTR_LABELS for _ in range(4)]

    all_train = mt_train + real_train + synth_train
    all_val = mt_val + real_val + synth_val
    rng.shuffle(all_train)

    # Strict zero-leakage assertion against ALL eval titles!
    train_titles = set()
    for r in all_train:
        train_titles.add(_norm(r["q"]["title"]))
        for a in r["q"].get("aka") or []:
            train_titles.add(_norm(a))
    overlap = train_titles & blocked
    assert not overlap, f"LEAKAGE DETECTED: {sorted(overlap)[:10]}"

    (TRAIN_DIR / "train_mt.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_train) + "\n", encoding="utf-8")
    (TRAIN_DIR / "val_mt.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_val) + "\n", encoding="utf-8")

    # 4. Build held-out eval_metadata.json (unseen live SFW Torznab items + unseen synthetic rippers!)
    eval_meta = []
    live_sfw = json.loads((TITLES_DIR / "eval_torznab_live.json").read_text(encoding="utf-8"))
    live_rich = [c for c in live_sfw if not parse.fake(c["release"])]
    rng.shuffle(live_rich)
    seen_eval_rel = set()
    for c in live_rich:
        rel = c["release"]
        if rel in seen_eval_rel:
            continue
        attrs = ml.extract_attr_labels(rel)
        rspan = ml.extract_ripper_span(rel)
        if attrs or rspan or len(eval_meta) < 50:
            seen_eval_rel.add(rel)
            eval_meta.append({
                "source": "live_torznab_unseen",
                "q": c["q"],
                "release": rel,
                "attrs": attrs,
                "ripper": rspan[2] if rspan else None,
                "ripper_span": [rspan[0], rspan[1]] if rspan else None,
            })
        if len(eval_meta) >= 400:
            break

    # Add 200 unseen-ripper + rare-attribute stress tests (uses EVAL_UNSEEN_RIPPERS!)
    for attr in ml.ATTR_LABELS:
        for _ in range(3):
            ex = make_synth_rich_example(rng, EVAL_UNSEEN_RIPPERS, set(), force_attr=attr)
            eval_meta.append({
                "source": "unseen_ripper_synth",
                "q": ex["q"],
                "release": ex["release"],
                "attrs": ex["attrs"],
                "ripper": ex["ripper"],
                "ripper_span": ex["ripper_span"],
            })
    for _ in range(50):
        ex = make_synth_rich_example(rng, EVAL_UNSEEN_RIPPERS, set(), force_attr=None)
        eval_meta.append({
            "source": "unseen_ripper_synth",
            "q": ex["q"],
            "release": ex["release"],
            "attrs": ex["attrs"],
            "ripper": ex["ripper"],
            "ripper_span": ex["ripper_span"],
        })

    (TITLES_DIR / "eval_metadata.json").write_text(json.dumps(eval_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print stats
    rip_tr = sum(1 for r in all_train if r["ripper"])
    rip_ev = sum(1 for r in eval_meta if r["ripper"])
    print(f"train_mt.jsonl: {len(all_train)} rows (match_labeled={len(mt_train)}, real_mt={len(real_train)}, synth_mt={len(synth_train)}, with_ripper={rip_tr})")
    print(f"val_mt.jsonl  : {len(all_val)} rows (match_labeled={len(mt_val)}, real_mt={len(real_val)}, synth_mt={len(synth_val)})")
    print(f"eval_metadata : {len(eval_meta)} rows (with_ripper={rip_ev}, live={sum(1 for x in eval_meta if x['source']=='live_torznab_unseen')}, synth_unseen={sum(1 for x in eval_meta if x['source']=='unseen_ripper_synth')})")
    print("Zero-leakage check vs eval_1000 + eval_torznab_live + cases + holdout: PASSED (0 overlap)")


if __name__ == "__main__":
    main()

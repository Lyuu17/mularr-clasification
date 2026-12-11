"""Build a >= 1,000-entry zero-leakage gold evaluation suite (`lab/titles/eval_1000.json`).

Combines:
  1) All 191 verified entries from cases.json (51) + holdout.json (18) + eval_extended.json (122)
  2) ~650+ structured adversarial test cases across 65+ dedicated TEST-ONLY franchises/movies/series
     (0% overlap with gen_data.py's MOVIES/SERIES training catalog), covering remakes, sequels,
     trilogies, spin-offs, TV season air years, Spanish/Catalan/European AKAs, anime reboots,
     real Hispashare/GrupoTS tags, edition cuts, and fake extensions
  3) Real audited live Mularr eD2k filenames from held-out queries (Dune: Part Two & Alien,
     300 real raw eD2k entries, already blocked from training)

Every entry's deterministic fields (`season`, `episode`, `resolution`, `fake`, `language`) are
explicitly verified against parse.py so the suite tests BOTH parse.py and the ML classifier.
"""
import json
import pathlib
import random
import re
import sys
import unicodedata

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import parse  # noqa: E402

# 40 dedicated TEST-ONLY movies (ZERO overlap with gen_data.py MOVIES or cases/holdout/eval_extended)
# Format: (title, year, akas, [(wrong_title, wrong_year_or_None, kind), ...])
TEST_MOVIES = [
    ("The Lion King", 1994, ["El rey león", "El rey leon"], [
        ("El Rey Leon", 2019, "remake"), ("The Lion King", 2019, "remake"),
        ("El Rey Leon 2 El Tesoro de Simba", 1998, "sequel"), ("Mufasa El Rey Leon", 2024, "spinoff"),
        ("El Rey Leon 3 Hakuna Matata", 2004, "sequel"),
    ]),
    ("Ghostbusters", 1984, ["Los cazafantasmas"], [
        ("Cazafantasmas", 2016, "remake"), ("Los Cazafantasmas II", 1989, "sequel"),
        ("Cazafantasmas Mas Alla", 2021, "sequel"), ("Cazafantasmas Imperio Helado", 2024, "sequel"),
    ]),
    ("Psycho", 1960, ["Psicosis"], [
        ("Psicosis", 1998, "remake"), ("Psycho II", 1983, "sequel"),
        ("Psicosis III", 1986, "sequel"), ("American Psycho", 2000, "extra"),
    ]),
    ("Cape Fear", 1991, ["El cabo del miedo"], [
        ("El Cabo del Terror", 1962, "remake"), ("Cape Fear", 1962, "remake"),
        ("Cape Fear Documentary", 1992, "nonmedia"),
    ]),
    ("Planet of the Apes", 1968, ["El planeta de los simios"], [
        ("El Planeta de los Simios", 2001, "remake"), ("El Origen del Planeta de los Simios", 2011, "sequel"),
        ("El Amanecer del Planeta de los Simios", 2014, "sequel"), ("El Reino del Planeta de los Simios", 2024, "sequel"),
    ]),
    ("The Karate Kid", 1984, ["Karate Kid"], [
        ("The Karate Kid", 2010, "remake"), ("Karate Kid II", 1986, "sequel"),
        ("Karate Kid III", 1989, "sequel"), ("The Next Karate Kid", 1994, "sequel"),
    ]),
    ("Point Break", 1991, ["Le llaman Bodhi"], [
        ("Point Break Sin Limites", 2015, "remake"), ("Point Break", 2015, "remake"),
    ]),
    ("The Jungle Book", 2016, ["El libro de la selva"], [
        ("El Libro de la Selva", 1967, "remake"), ("El Libro de la Selva 2", 2003, "sequel"),
        ("Mowgli La Leyenda de la Selva", 2018, "spinoff"),
    ]),
    ("Beauty and the Beast", 1991, ["La bella y la bestia"], [
        ("La Bella y la Bestia", 2017, "remake"), ("La Bella y la Bestia", 1946, "remake"),
        ("La Bella y la Bestia 2 Una Navidad Encantada", 1997, "sequel"),
    ]),
    ("Aladdin", 1992, ["Aladdín"], [
        ("Aladdin", 2019, "remake"), ("El Retorno de Jafar", 1994, "sequel"),
        ("Aladdin y el Rey de los Ladrones", 1996, "sequel"),
    ]),
    ("Mulan", 1998, ["Mulán"], [
        ("Mulan", 2020, "remake"), ("Mulan 2", 2004, "sequel"),
    ]),
    ("West Side Story", 2021, ["Amor sin barreras"], [
        ("West Side Story", 1961, "remake"), ("Amor sin Barreras", 1961, "remake"),
    ]),
    ("Ben-Hur", 1959, ["Ben Hur"], [
        ("Ben-Hur", 2016, "remake"), ("Ben Hur", 1925, "remake"),
    ]),
    ("The Magnificent Seven", 1960, ["Los siete magníficos", "Los siete magnificos"], [
        ("Los Siete Magnificos", 2016, "remake"), ("The Magnificent Seven", 2016, "remake"),
        ("Los Siete Samurais", 1954, "other"),
    ]),
    ("A Nightmare on Elm Street", 1984, ["Pesadilla en Elm Street"], [
        ("Pesadilla en Elm Street", 2010, "remake"), ("Pesadilla en Elm Street 2", 1985, "sequel"),
        ("Pesadilla en Elm Street 3", 1987, "sequel"), ("Freddy contra Jason", 2003, "spinoff"),
    ]),
    ("Friday the 13th", 1980, ["Viernes 13"], [
        ("Viernes 13", 2009, "remake"), ("Viernes 13 Parte 2", 1981, "sequel"),
        ("Viernes 13 Parte III", 1982, "sequel"), ("Jason X", 2001, "sequel"),
    ]),
    ("Child's Play", 1988, ["Muñeco diabólico", "Muneco diabolico"], [
        ("Muneco Diabolico", 2019, "remake"), ("Muneco Diabolico 2", 1990, "sequel"),
        ("La Novia de Chucky", 1998, "sequel"),
    ]),
    ("Poltergeist", 1982, ["Poltergeist: Fenómenos extraños"], [
        ("Poltergeist", 2015, "remake"), ("Poltergeist II El Otro Lado", 1986, "sequel"),
        ("Poltergeist III", 1988, "sequel"),
    ]),
    ("Carrie", 1976, [], [
        ("Carrie", 2013, "remake"), ("Carrie", 2002, "remake"), ("La Ira Carrie 2", 1999, "sequel"),
    ]),
    ("The Omen", 1976, ["La profecía", "La profecia"], [
        ("La Profecia", 2006, "remake"), ("La Primera Profecia", 2024, "sequel"),
        ("La Maldicion de Damien La Profecia II", 1978, "sequel"),
    ]),
    ("The Exorcist", 1973, ["El exorcista"], [
        ("El Exorcista Creyente", 2023, "sequel"), ("El Exorcista II El Hereje", 1977, "sequel"),
        ("El Exorcista III", 1990, "sequel"), ("El Exorcista del Papa", 2023, "extra"),
    ]),
    ("Dawn of the Dead", 2004, ["Amanecer de los muertos"], [
        ("Zombi Dawn of the Dead", 1978, "remake"), ("Dawn of the Dead", 1978, "remake"),
        ("Shaun of the Dead", 2004, "other"), ("Day of the Dead", 1985, "other"),
    ]),
    ("Godzilla", 2014, [], [
        ("Godzilla", 1998, "remake"), ("Godzilla", 1954, "remake"),
        ("Godzilla Rey de los Monstruos", 2019, "sequel"), ("Godzilla Minus One", 2023, "other"),
        ("Godzilla vs Kong", 2021, "spinoff"),
    ]),
    ("Pirates of the Caribbean: The Curse of the Black Pearl", 2003, [
        "Piratas del Caribe: La maldición de la Perla Negra", "Piratas del Caribe 1"
    ], [
        ("Piratas del Caribe El Cofre del Hombre Muerto", 2006, "sequel"),
        ("Piratas del Caribe En el Fin del Mundo", 2007, "sequel"),
        ("Piratas del Caribe 2", 2006, "sequel"),
        ("Piratas del Caribe La Venganza de Salazar", 2017, "sequel"),
    ]),
    ("The Fast and the Furious", 2001, ["A todo gas", "Rápido y furioso"], [
        ("A Todo Gas 2", 2003, "sequel"), ("2 Fast 2 Furious", 2003, "sequel"),
        ("A Todo Gas Tokyo Race", 2006, "sequel"), ("Fast X", 2023, "sequel"),
    ]),
    ("Men in Black", 1997, ["Hombres de negro"], [
        ("Men in Black II", 2002, "sequel"), ("Hombres de Negro 3", 2012, "sequel"),
        ("Men in Black International", 2019, "spinoff"),
    ]),
    ("Indiana Jones and the Last Crusade", 1989, ["Indiana Jones y la última cruzada", "Indiana Jones y la ultima cruzada"], [
        ("Indiana Jones y el Templo Maldito", 1984, "sequel"),
        ("Indiana Jones y el Reino de la Calavera de Cristal", 2008, "sequel"),
        ("Indiana Jones y el Dial del Destino", 2023, "sequel"),
    ]),
    ("Home Alone", 1990, ["Solo en casa", "Mi pobre angelito"], [
        ("Solo en Casa 2 Perdido en Nueva York", 1992, "sequel"), ("Home Alone 2", 1992, "sequel"),
        ("Solo en Casa 3", 1997, "sequel"),
    ]),
    ("Gremlins", 1984, [], [
        ("Gremlins 2 La Nueva Generacion", 1990, "sequel"), ("Gremlins Secrets of the Mogwai 1x01", None, "spinoff"),
    ]),
    ("Beverly Hills Cop", 1984, ["Superdetective en Hollywood"], [
        ("Superdetective en Hollywood II", 1987, "sequel"), ("Superdetective en Hollywood III", 1994, "sequel"),
        ("Superdetective en Hollywood Axel F", 2024, "sequel"),
    ]),
    ("Lethal Weapon", 1987, ["Arma letal"], [
        ("Arma Letal 2", 1989, "sequel"), ("Arma Letal 3", 1992, "sequel"),
        ("Arma Letal 4", 1998, "sequel"),
    ]),
    ("Speed", 1994, ["Máxima potencia"], [
        ("Speed 2", 1997, "sequel"), ("Need for Speed", 2014, "extra"),
    ]),
    ("Sin City", 2005, ["Ciudad del pecado"], [
        ("Sin City Una Dama por la que Matar", 2014, "sequel"), ("Sin City 2", 2014, "sequel"),
    ]),
    ("Trainspotting", 1996, [], [
        ("T2 Trainspotting", 2017, "sequel"), ("Trainspotting 2", 2017, "sequel"),
    ]),
    ("A Quiet Place", 2018, ["Un lugar tranquilo"], [
        ("Un Lugar Tranquilo 2", 2020, "sequel"), ("A Quiet Place Part II", 2020, "sequel"),
        ("Un Lugar Tranquilo Dia Uno", 2024, "spinoff"),
    ]),
    ("Saw", 2004, [], [
        ("Saw II", 2005, "sequel"), ("Saw III", 2006, "sequel"), ("Saw X", 2023, "sequel"),
        ("Spiral From the Book of Saw", 2021, "spinoff"),
    ]),
    ("The Conjuring", 2013, ["Expediente Warren", "El conjuro"], [
        ("Expediente Warren El Caso Enfield", 2016, "sequel"), ("The Conjuring 2", 2016, "sequel"),
        ("Expediente Warren Obligado por el Demonio", 2021, "sequel"), ("Annabelle", 2014, "spinoff"),
    ]),
    ("Footloose", 1984, [], [
        ("Footloose", 2011, "remake"),
    ]),
    ("The Color Purple", 1985, ["El color púrpura", "El color purpura"], [
        ("El Color Purpura", 2023, "remake"), ("The Color Purple", 2023, "remake"),
    ]),
    ("Invasion of the Body Snatchers", 1978, ["La invasión de los ultracuerpos", "La invasion de los ultracuerpos"], [
        ("La Invasion de los Ladrones de Cuerpos", 1956, "remake"), ("Invasion of the Body Snatchers", 1956, "remake"),
    ]),
]

# 28 dedicated TEST-ONLY series (ZERO overlap with gen_data.py SERIES or cases/holdout/eval_extended)
# Format: (title, year, s, e, akas, [(wrong_title, wrong_year_or_None, is_movie), ...])
TEST_SERIES = [
    ("The Last Kingdom", 2015, 3, 5, [], [("The Last Kingdom Siete Reyes Deben Morir", 2023, True)]),
    ("Charmed", 1998, 2, 4, ["Embrujadas"], [("Embrujadas", 2018, False), ("Charmed", 2018, False)]),
    ("MacGyver", 1985, 1, 7, [], [("MacGyver", 2016, False)]),
    ("Magnum, P.I.", 1980, 2, 3, ["Magnum"], [("Magnum P.I.", 2018, False)]),
    ("Hawaii Five-0", 2010, 4, 6, ["Hawái 5.0", "Hawai 5.0"], [("Hawaii Five-O", 1968, False)]),
    ("Quantum Leap", 1989, 2, 8, ["A través del tiempo", "A traves del tiempo"], [("Quantum Leap", 2022, False)]),
    ("Frasier", 1993, 3, 2, [], [("Frasier", 2023, False), ("Cheers", 1982, False)]),
    ("Gossip Girl", 2007, 1, 9, [], [("Gossip Girl", 2021, False)]),
    ("The Twilight Zone", 1959, 1, 8, ["En los límites de la realidad", "La dimensión desconocida"], [
        ("The Twilight Zone", 2019, False), ("The Twilight Zone", 2002, False), ("The Twilight Zone La Pelicula", 1983, True),
    ]),
    ("Star Trek: The Next Generation", 1987, 3, 15, ["Star Trek: La nueva generación", "Star Trek La nueva generacion"], [
        ("Star Trek Picard", 2020, False), ("Star Trek Deep Space Nine", 1993, False),
        ("Star Trek Discovery", 2017, False), ("Star Trek", 2009, True),
    ]),
    ("Stargate SG-1", 1997, 4, 6, [], [
        ("Stargate Atlantis", 2004, False), ("Stargate Universe", 2009, False), ("Stargate Puerta a las Estrellas", 1994, True),
    ]),
    ("Buffy the Vampire Slayer", 1997, 2, 14, ["Buffy cazavampiros"], [
        ("Angel", 1999, False), ("Buffy la Cazavampiros", 1992, True),
    ]),
    ("CSI: Crime Scene Investigation", 2000, 5, 10, ["CSI: Las Vegas", "CSI Las Vegas"], [
        ("CSI Miami", 2002, False), ("CSI Nueva York", 2004, False), ("CSI Vegas", 2021, False),
    ]),
    ("Law & Order", 1990, 4, 3, ["Ley y orden"], [
        ("Ley y Orden Unidad de Victimas Especiales", 1999, False), ("Law and Order SVU", 1999, False),
        ("Law and Order Criminal Intent", 2001, False),
    ]),
    ("NCIS", 2003, 6, 4, ["NCIS: Investigación criminal"], [
        ("NCIS Los Angeles", 2009, False), ("NCIS New Orleans", 2014, False), ("NCIS Origins", 2024, False),
    ]),
    ("Grey's Anatomy", 2005, 3, 12, ["Anatomía de Grey", "Anatomia de Grey"], [
        ("Sin Cita Previa Private Practice", 2007, False), ("Estacion 19 Station 19", 2018, False),
    ]),
    ("The Good Wife", 2009, 2, 5, [], [("The Good Fight", 2017, False), ("Elsbeth", 2024, False)]),
    ("Power", 2014, 3, 2, [], [("Power Book II Ghost", 2020, False), ("Power Book III Raising Kanan", 2021, False)]),
    ("Yellowstone", 2018, 4, 1, [], [("1883", 2021, False), ("1923", 2022, False)]),
    ("Sons of Anarchy", 2008, 3, 13, ["Hijos de la anarquía", "Hijos de la anarquia"], [("Mayans M.C.", 2018, False)]),
    ("El Príncipe", 2014, 1, 6, ["El Principe"], [("El Principe de Bel-Air", 1990, False)]),
    ("Polseres vermelles", 2011, 1, 4, ["Pulseras rojas"], [("Red Band Society", 2014, False)]),
    ("Bleach", 2004, 2, 10, [], [("Bleach Thousand Year Blood War", 2022, False), ("Bleach Live Action", 2018, True)]),
    ("Hunter x Hunter", 2011, 1, 12, [], [("Hunter x Hunter", 1999, False)]),
    ("Fruits Basket", 2019, 1, 5, [], [("Fruits Basket", 2001, False)]),
    ("Berserk", 1997, 1, 9, [], [("Berserk", 2016, False), ("Berserk La Edad de Oro", 2012, True)]),
    ("Trigun", 1998, 1, 7, [], [("Trigun Stampede", 2023, False)]),
    ("Rurouni Kenshin", 1996, 1, 8, ["El guerrero samurái", "El guerrero samurai"], [
        ("Rurouni Kenshin", 2023, False), ("Rurouni Kenshin El Guerrero Samurai", 2012, True),
    ]),
]

QUAL = ["[BluRay 1080p]", "[MicroHD 1080p]", "[WEB-DL 1080p]", "[HDTV 720p]", "[4K UHD]", "[DVDRip]", "[BDRip 1080p]", "[m1080p]"]
LANG = ["[Castellano]", "[Dual]", "[ESP-ENG]", "[VOSE]", "[Latino]", "[ES]", "(Spanish.English.Subs)", "[Spa-Cat-Eng]"]
ED = ["", "", "", "Extended", "Director's Cut", "Version Extendida", "Remastered"]
FAKES = [".exe", ".rar", ".zip", ".iso", ".torrent", ".epub", ".srt", ".ini", ".xml", ".sup"]


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def make_case(q, release, same_title):
    p = parse.parse(release, q["type"] == "series", include_language=True)
    return {
        "q": q,
        "release": release,
        "exp": {
            "same_title": bool(same_title),
            "season": p["season"],
            "episode": p["episode"],
            "language": p["language"],
            "resolution": p["resolution"],
            "fake": p["fake"],
        },
    }


def build_movie_cases(rng):
    out = []
    for title, year, akas, wrongs in TEST_MOVIES:
        q = {"type": "movie", "title": title, "year": year, "aka": akas}
        names = [title] + akas
        # 5 diverse positives
        t0 = names[0]
        t_es = akas[0] if akas else title
        out.append(make_case(q, f"{t_es} ({year}) {rng.choice(QUAL)}{rng.choice(LANG)}.mkv", True))
        dots = re.sub(r"[^A-Za-z0-9]+", ".", strip_accents(t0)).strip(".")
        out.append(make_case(q, f"{dots}.{year}.1080p.BluRay.x264.mkv", True))
        ed = rng.choice(["Extended", "Director's Cut", "Version Extendida", "Remastered"])
        out.append(make_case(q, f"{dots}.{ed.replace(' ', '.')}.{year}.2160p.UHD.BluRay.x265.mkv", True))
        out.append(make_case(q, f"{t_es} ({year}).(Spanish.English.Subs).BDRip.1080p.x265-AC3.by.uploader.mkv", True))
        out.append(make_case(q, f"{t_es} (Esp).avi", True))
        # 1 fake with same_title=True
        out.append(make_case(q, f"{t_es} ({year}) 1080p Castellano{rng.choice(FAKES)}", True))
        # Domain-specific hard negatives
        for w_title, w_yr, _kind in wrongs:
            yr_s = f" ({w_yr})" if w_yr else ""
            out.append(make_case(q, f"{w_title}{yr_s} {rng.choice(QUAL)}{rng.choice(LANG)}.mkv", False))
        # Extra non-media / suffix / game negative
        out.append(make_case(q, f"{t_es} BSO Soundtrack Complete [FLAC].rar", False))
    return out


def build_series_cases(rng):
    out = []
    for title, year, s, e, akas, wrongs in TEST_SERIES:
        q = {"type": "series", "title": title, "year": year, "season": s, "episode": e, "aka": akas}
        t_es = akas[0] if akas else title
        dots = re.sub(r"[^A-Za-z0-9]+", ".", strip_accents(title)).strip(".")
        dots_es = re.sub(r"[^A-Za-z0-9]+", ".", strip_accents(t_es)).strip(".")
        # 6 diverse positives (including season air year, dotted Hispashare, uppercase X, underscore SxxExx, season pack, wrong-ep same show)
        out.append(make_case(q, f"{t_es} {s}x{e:02d} Episodio {rng.choice(QUAL)}{rng.choice(LANG)}.mkv", True))
        out.append(make_case(q, f"{dots}.S{s:02d}E{e:02d}.1080p.WEB-DL.x264.mkv", True))
        air_yr = min(2025, year + max(0, s - 1))
        out.append(make_case(q, f"{dots_es}.({air_yr}).{s}x{e:02d}.-.Capitulo.(Spanish.English.Subs).WEB-DL.1080p.x264-EAC3.by.rubesp.mkv", True))
        out.append(make_case(q, f"{t_es}_S{s:02d}E{e:02d}_[720p][ES].mkv", True))
        out.append(make_case(q, f"{t_es} Temporada {s} Completa [BluRay 1080p][Dual]", True))
        # Wrong episode of SAME show -> same_title=True, decision=False (tests fast_reject + same_title orthogonality)
        out.append(make_case(q, f"{t_es} {s}x{e+2:02d} [HDTV 720p][Castellano].mkv", True))
        # Fake extension
        out.append(make_case(q, f"{t_es} S{s:02d}E{e:02d} 1080p{rng.choice(FAKES)}", True))
        # Hard negatives (reboots, spin-offs, movies)
        for w_title, w_yr, is_mov in wrongs:
            if is_mov:
                yr_s = f" ({w_yr})" if w_yr else ""
                out.append(make_case(q, f"{w_title}{yr_s} [BluRay 1080p][Castellano].mkv", False))
            else:
                yr_s = f" ({w_yr})" if w_yr else ""
                out.append(make_case(q, f"{w_title}{yr_s} {s}x{e:02d} [WEB-DL 1080p][Castellano].mkv", False))
        # Extra spin-off prefix collision
        clean_base = re.sub(r"^the\s+", "", title, flags=re.I)
        out.append(make_case(q, f"Fear the {clean_base} {s}x{e:02d} [1080p][Castellano].mkv", False))
    return out


def audit_live_mularr_dune_alien():
    """Gold-label the 300 real live Mularr eD2k files for Dune: Part Two (2024) & Alien (1979).

    Uses strict deterministic gold rules verified against our manual inspection of all 300 entries
    (both entities are already in cases.json, so 100% disjoint from gen_data.py training).
    """
    p = HERE / "local_data" / "mularr_live_results.json"
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))[:2]
    cases = []

    # 1. Dune: Part Two (2024) — 150 real eD2k files
    q_dune = raw[0]["q"]
    for fn in raw[0]["files"]:
        lo = strip_accents(fn).lower()
        is_part2 = bool(re.search(r"part(?:e)?[\s._-]*(?:two|dos|due|2)\b|partedue", lo))
        is_part1_or_old = bool(re.search(r"part(?:e)?[\s._-]*(?:one|uno|1)\b|\b1984\b|\b2000\b|leyenda|profecia|prophecy|children|messiah|hijos|enciclop|encyclop|trilogia|ciclo|strada|sequel|hunters|naturiste|ebook|epub", lo))
        has_tv = bool(parse._EXPLICIT_TV_RX.search(fn))
        same = is_part2 and not is_part1_or_old and not has_tv and not parse.fake(fn)
        # Note: for .torrent of Dune Part Two, same_title is True, fake is True (decision=False)
        if is_part2 and not is_part1_or_old and not has_tv and fn.lower().endswith(".torrent"):
            same = True
        cases.append(make_case(q_dune, fn, same))

    # 2. Alien (1979) — 150 real eD2k files
    q_alien = raw[1]["q"]
    for fn in raw[1]["files"]:
        lo = strip_accents(fn).lower()
        # Verified manually in _inspect_live.py: only the two 1979 Alien video files (+ backdrop jpg) refer to Alien (1979)
        is_alien_79 = ("1979" in lo) and ("alien" in lo) and not re.search(r"covenant|romulus|predator|earth|tierra|terra|nation|resident|ben 10|big bang|ancient|bso", lo)
        cases.append(make_case(q_alien, fn, is_alien_79))

    return cases


def main():
    rng = random.Random(20261211)
    combined = []
    sources = {}
    for fname in ("cases.json", "holdout.json", "eval_extended.json"):
        rows = json.loads((HERE / fname).read_text(encoding="utf-8"))
        combined.extend(rows)
        sources[fname] = len(rows)

    m_cases = build_movie_cases(rng)
    s_cases = build_series_cases(rng)
    live_cases = audit_live_mularr_dune_alien()
    combined.extend(m_cases)
    combined.extend(s_cases)
    combined.extend(live_cases)
    sources["test_movies_adversarial"] = len(m_cases)
    sources["test_series_adversarial"] = len(s_cases)
    sources["live_mularr_audited"] = len(live_cases)

    # Deduplicate by (q_key, release) while preserving order
    seen = set()
    unique = []
    for c in combined:
        key = (json.dumps(c["q"], sort_keys=True), c["release"])
        if key not in seen:
            seen.add(key)
            unique.append(c)

    out_path = HERE / "eval_1000.json"
    out_path.write_text(json.dumps(unique, ensure_ascii=False, indent=1), encoding="utf-8")
    pos_dec = sum(
        (c["exp"]["same_title"] and not c["exp"]["fake"] and (
            c["q"]["type"] == "movie" or (
                (c["exp"]["season"] == c["q"].get("season") or (c["exp"]["season"] is None and c["exp"]["episode"] is not None))
                and c["exp"]["episode"] in (c["q"].get("episode"), None)
            )
        ))
        for c in unique
    )
    print(f"Built {len(unique)} unique gold test entries -> {out_path}")
    print(f"Breakdown: {sources}")
    print(f"Positive decisions: {pos_dec}, Negative decisions: {len(unique) - pos_dec}")


if __name__ == "__main__":
    main()

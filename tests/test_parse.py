"""Unit and regression tests for lab/titles/parse.py."""
import json
import pathlib
import sys
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
TITLES_DIR = ROOT / "lab"
sys.path.insert(0, str(SRC_DIR))

import parse  # noqa: E402


@pytest.mark.parametrize("filename", ["cases.json", "holdout.json"])
def test_dataset_exact_parse_and_language(filename):
    cases = json.loads((TITLES_DIR / filename).read_text(encoding="utf-8"))
    for c in cases:
        got = parse.parse(c["release"], c["q"]["type"] == "series", include_language=True)
        for field in ("season", "episode", "resolution", "fake", "language"):
            assert got[field] == c["exp"][field], f"{c['release']} [{field}]: {got[field]} != {c['exp'][field]}"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Show.Name.x264.Castellano.mkv", (None, None)),
        ("Show Name [H265][10bit][Castellano].mkv", (None, None)),
        ("Show Name [AC3 640kbps][x264].mkv", (None, None)),
        ("The 100 [Castellano][x264].mkv", (None, None)),
        ("The 100 Temporada 1 [x264].mkv", (1, None)),
        ("Los Simpson 3501 [HDTV][Castellano].avi", (35, 1)),
        ("Cuentame como paso 2204 [HDTV 720p].mp4", (22, 4)),
        ("Succession - Temporada 4 [Caps.401-410][WEB-DL 1080p][Dual].mkv", (4, None)),
        ("Friends - 10x17-18 El ultimo [DVDRip][Castellano].avi", (10, 17)),
        ("Suenos de libertad - Capitulo 120 [HDTV 720p].mp4", (None, 120)),
        ("Breaking.Bad.S05E14.Ozymandias.1080p.BluRay.x264.mkv", (5, 14)),
        ("Rick y Morty_S07E01_How Poopy Got His Poop Back.mp4", (7, 1)),
        ("[S02.E14] Avatar - La Leggenda Di Aang.mkv", (2, 14)),
        ("Avatar_s3e11-The Day of Black Sun.avi", (3, 11)),
        ("Futurama.7X12.Revuelta.Mutante.mkv", (7, 12)),
        ("La que se avecina 7xE01 Making Of Capitulo 1.avi", (7, 1)),
        ("(La que se avecina T11) Capitulo 01.- Un vacio de poder.avi", (11, 1)),
        ("El Senor de los Anillos Los Anillos de Poder 3xE12.mkv", (3, 12)),
    ],
)
def test_season_episode_regressions(name, expected):
    assert parse.season_episode(name, is_series=True) == expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Movie (2024) [ESP][1080p].mkv", "castellano"),
        ("Movie (2024) [SPA][BluRay].mkv", "castellano"),
        ("Movie (2024) [ESP-ENG][1080p].mkv", "dual"),
        ("Movie (2024) [Español Latino][1080p].mkv", "latino"),
        ("Movie (2024) [1080p][Multi-Subs].mkv", "unknown"),
        ("Movie (2024) [1080p][Multi].mkv", "dual"),
        ("Movie (2024) [VOSE][720p].mkv", "vose"),
        ("Movie (2024) [VOS][720p].mkv", "vose"),
        ("Movie (2024) [Català][1080p].mkv", "other"),
        ("Movie.2024.1080p.WEB-DL.x264.mkv", "english"),
        ("Stranger Things S04E01 [720p][ES].mkv", "castellano"),
        ("Stranger.Things.4x01.Capitolo.Uno.ITA.WEBRip.x264.mkv", "other"),
        ("Avatar.mkv", "unknown"),
        ("La vida es bella (1997).mkv", "unknown"),
        ("十二猴子.12.Monkeys.S03E07.中英字幕.HDTVrip.720P-人人影视.mp4", "unknown"),
        ("Children.Of.Dune.(Дети.Дюны).CD1.avi", "unknown"),
    ],
)
def test_language_regressions(name, expected):
    assert parse.language(name) == expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Movie.2024.1080p.WEB.h264.mkv", "WEB-DL"),
        ("Movie.2024.1080p.WEBRip.x264.mkv", "WEBRip"),
        ("Movie.2024.2160p.BDRemux.mkv", "BluRay Remux"),
        ("Movie [MicroHD 1080p].mkv", "BluRay"),
        ("Movie [DVDRip].avi", "DVDRip"),
    ],
)
def test_source_regressions(name, expected):
    assert parse.source(name) == expected


@pytest.mark.parametrize(
    "name,is_fake",
    [
        ("Movie.mkv", False),
        ("Movie.m2ts", False),
        ("Movie.webm", False),
        ("Movie.ts", False),
        ("Breaking.Bad.2x06.Peekaboo.(Spanish.English.Subs).HD.1080p.HEVC-AAC.by.Geot", False),
        ("Movie.exe", True),
        ("Movie.rar", True),
        ("Movie.zip", True),
        ("Movie.scr", True),
        ("Movie.iso", True),
        ("Movie.lnk", True),
        ("Dune.Part.Two.2024.avi.torrent", True),
        ("Frank Herbert - Dune.epub", True),
        ("Ancient.Aliens.8x08.mp4.vsmeta", True),
        ("Show.S01E01.srt", True),
        ("Blade.Runner.1982.Final.Cut.smi", True),
        ("AVATAR.2009.DVDSCR.XviD.avi.ini", True),
        ("Stranger Things - 4x01 - mediainfo.xml", True),
        ("avatar_80.gif.v1563358799", True),
        ("Jurassic_Park_III_0.jpg.cache.0.overlay", True),
        ("Jurassic.Park.SPA.sup", True),
        ("El Resplandor - King Stephen.azw3", True),
        ("El resplandor - Stephen King.kfx", True),
        ("Star Wars (USA).gg", True),
        ("Tolkien - Isengard.epub_1", True),
        ("El juego del calamar 2x01.mp4@SynoEAStream", True),
        ("Star.Wars.Complete.emulecollection", True),
        ("Matrix.1999.Info.mht", True),
        ("Amiga.Game.Disk1.adf", True),
        ("Movie.2024.1080p.mkv.loaded", True),
    ],
)
def test_fake_extensions(name, is_fake):
    assert parse.fake(name) is is_fake


def test_fast_reject():
    q_movie = {"type": "movie", "title": "Alien", "year": 1979}
    rel_tv = "Alien.-.Pianeta.Terra.1x03.Metamorfosi.ITA.WEB-DL.mkv"
    assert parse.fast_reject(q_movie, parse.parse(rel_tv, False), rel_tv) == (True, "tv_episode_for_movie")
    q_dune2 = {"type": "movie", "title": "Dune: Part Two", "year": 2024}
    assert parse.fast_reject(q_dune2, parse.parse("Dune (2021) [1080p].mkv", False), "Dune (2021) [1080p].mkv")[0] is True
    assert parse.fast_reject(q_dune2, parse.parse("Dune Parte Dos (2024).mkv", False), "Dune Parte Dos (2024).mkv")[0] is False
    q_br = {"type": "movie", "title": "Blade Runner 2049", "year": 2017}
    assert parse.fast_reject(q_br, parse.parse("Blade Runner 2049 (2017).mkv", False), "Blade Runner 2049 (2017).mkv")[0] is False
    assert parse.fast_reject(q_br, parse.parse("Blade Runner (1982).mkv", False), "Blade Runner (1982).mkv")[0] is True
    q_series = {"type": "series", "title": "Breaking Bad", "year": 2008, "season": 5, "episode": 14}
    assert parse.fast_reject(q_series, parse.parse("Breaking Bad 5x04 [HDTV].avi", True))[0] is True
    assert parse.fast_reject(q_series, parse.parse("Breaking Bad 5x14 [HDTV].avi", True))[0] is False
    assert parse.fast_reject(q_series, parse.parse("Breaking Bad Temporada 5 Completa [HDTV]", True))[0] is False
    assert parse.fast_reject(q_series, parse.parse("Breaking Bad S05E14.zip", True))[0] is True
    assert parse.fast_reject(q_series, parse.parse("El Camino (2019) [1080p].mkv", True))[0] is True


def test_format_arr_title():
    q_s = {"type": "series", "title": "The Office", "year": 2005, "season": 2, "episode": 3}
    rel_s = "La Oficina (The Office) - Temporada 2 [HDTV][Cap.203][Español Castellano].avi"
    p_s = parse.parse(rel_s, True, include_language=True)
    assert parse.format_arr_title(q_s, p_s, rel_s) == "The Office (2005) S02E03 480p HDTV SPANiSH"

    q_m = {"type": "movie", "title": "Dune: Part Two", "year": 2024}
    rel_m = "Dune Parte Dos (2024) [BluRay 1080p][Castellano AC3 5.1].mkv"
    p_m = parse.parse(rel_m, False, include_language=True)
    assert parse.format_arr_title(q_m, p_m, rel_m) == "Dune: Part Two (2024) 1080p BluRay SPANiSH"

    q_dp = {"type": "movie", "title": "Deadpool 2", "year": 2018}
    rel_ita = "2018 - Deadpool - ita.avi"
    assert parse.format_arr_title(q_dp, parse.parse(rel_ita, False, include_language=True), rel_ita) == "Deadpool 2 (2018) ITALiAN"

    rel_ita_eng = "Deadpool.2.2018.UNRATED.ITA-ENG.BRRip.720p.x264-HD4ME.mkv"
    assert parse.format_arr_title(q_dp, parse.parse(rel_ita_eng, False, include_language=True), rel_ita_eng) == "Deadpool 2 (2018) 720p BluRay MULTi ITALiAN ENGLiSH"

    rel_fr = "Deadpool.2.2018.TRUEFRENCH.1080p.BluRay.x264.mkv"
    assert parse.format_arr_title(q_dp, parse.parse(rel_fr, False, include_language=True), rel_fr) == "Deadpool 2 (2018) 1080p BluRay FRENCH"

    rel_de = "Deadpool.2.2018.German.1080p.WEB-DL.mkv"
    assert parse.format_arr_title(q_dp, parse.parse(rel_de, False, include_language=True), rel_de) == "Deadpool 2 (2018) 1080p WEB-DL GERMAN"

    # Never duplicate "(2021) (2021)" when Sonarr/Radarr title already includes the year
    q_inv = {"type": "series", "title": "INVINCIBLE (2021)", "year": 2021, "season": 1, "episode": 1}
    rel_inv = "Invincible.S01E01.1080p.WEB-DL.MULTi.mkv"
    assert parse.format_arr_title(q_inv, parse.parse(rel_inv, True, include_language=True), rel_inv) == "INVINCIBLE (2021) S01E01 1080p WEB-DL MULTi SPANiSH"

    # Italian MULTI should NOT emit SPANiSH when Spanish isn't present
    q_loki = {"type": "series", "title": "Loki", "year": 2021, "season": 1, "episode": 1}
    rel_loki = "Loki.S01E01.Gloriosi.propositi.iTALIAN.MULTI.2160p.WEB.x265.10bit.HDR-MeM.mkv"
    assert parse.format_arr_title(
        q_loki,
        parse.parse(rel_loki, True, include_language=True),
        rel_loki,
        model_meta={"attrs": ["codec:x265", "bit:10bit", "hdr:HDR"], "ripper": "MeM"},
    ) == "Loki (2021) S01E01 2160p WEB-DL HDR 10bit x265 MULTi ITALiAN-MeM"

    # French MULTi.VF2 should emit MULTi FRENCH (not MULTi SPANiSH)
    q_br = {"type": "series", "title": "Blade Runner 2099", "year": 2026, "season": 1, "episode": 2}
    rel_vf2 = "Blade.Runner.2099.S01E02.MULTi.VF2.1080p.WEB.EAC3.5.1.Atmos.H264-FRQC.mkv"
    assert parse.format_arr_title(
        q_br,
        parse.parse(rel_vf2, True, include_language=True),
        rel_vf2,
        model_meta={"attrs": ["codec:H.264", "audio:EAC3", "audio:Atmos"], "ripper": "FRQC"},
    ) == "Blade Runner 2099 (2026) S01E02 1080p WEB-DL H.264 EAC3 Atmos MULTi FRENCH-FRQC"

    # Spanish subs integrados should emit VOSE (not SPANiSH)
    rel_vose = "Blade Runner 2099 (2026) 1x02 1080p - Birther of Worlds (Multisub) - Spanish subs integrados.mkv"
    assert parse.format_arr_title(
        q_br,
        parse.parse(rel_vose, True, include_language=True),
        rel_vose,
    ) == "Blade Runner 2099 (2026) S01E02 1080p VOSE"

    # WEBMux / DLMux map cleanly to WEB-DL
    assert parse.source("12.Monkeys.3x07.Cultura.iTA.AC3.WEBMux.x264-ADE.CreW.mkv") == "WEB-DL"
    assert parse.source("Mr.Robot.4x08.Richiesta.Scaduta.ITA.ENG.DLMux.XviD-Pir8.avi") == "WEB-DL"


def test_format_arr_title_with_multitask_encoding_and_ripper():
    q_dp = {"type": "movie", "title": "Deadpool 2", "year": 2018}
    rel1 = "Deadpool.2.2018.UNRATED.ITA-ENG.BRRip.720p.x264-HD4ME.mkv"
    assert parse.format_arr_title(
        q_dp,
        parse.parse(rel1, False, include_language=True),
        rel1,
        model_meta={"attrs": ["codec:x264", "ed:Unrated"], "ripper": "HD4ME"},
    ) == "Deadpool 2 (2018) Unrated 720p BluRay x264 MULTi ITALiAN ENGLiSH-HD4ME"

    q_pb = {"type": "movie", "title": "Pan's Labyrinth", "year": 2006}
    rel2 = "El.Laberinto.Del.Fauno.(PROPER).(2006).UHD.2160p.BDRip.DV.HDR10.HEVC.10b-AC3.By.Santos.(Hispamula).mkv"
    # Non-Remux BluRay emits H.265 (not HEVC) so Radarr never classifies as BR-DISK
    assert parse.format_arr_title(
        q_pb,
        parse.parse(rel2, False, include_language=True),
        rel2,
        model_meta={
            "attrs": ["flag:PROPER", "hdr:DV", "hdr:HDR10", "bit:10bit", "codec:H.265", "audio:AC3", "trk:Hispamula"],
            "ripper": "Santos",
        },
    ) == "Pan's Labyrinth (2006) PROPER 2160p BluRay DV HDR10 10bit H.265 AC3 ENGLiSH Hispamula-Santos"

    rel3 = "Blade.Runner.1982.Final.Cut.2160p.BDRemux.DV.HDR.HEVC.TrueHD.Atmos-NAHOM.mkv"
    q_br = {"type": "movie", "title": "Blade Runner", "year": 1982}
    # Remux emits HEVC cleanly
    assert parse.format_arr_title(
        q_br,
        parse.parse(rel3, False, include_language=True),
        rel3,
        model_meta={
            "attrs": ["ed:Final Cut", "hdr:DV", "hdr:HDR", "codec:H.265", "audio:TrueHD", "audio:Atmos"],
            "ripper": "NAHOM",
        },
    ) == "Blade Runner (1982) Final Cut 2160p BluRay Remux DV HDR HEVC TrueHD Atmos ENGLiSH-NAHOM"

    q_s = {"type": "series", "title": "The Mandalorian", "year": 2019, "season": 1, "episode": 1}
    rel4 = "The.Mandalorian.S01E01.1080p.DSNP.WEB-DL.DDP5.1.Atmos.AV1.Castellano.[GrupoTS].mkv"
    assert parse.format_arr_title(
        q_s,
        parse.parse(rel4, True, include_language=True),
        rel4,
        model_meta={
            "attrs": ["svc:DSNP", "codec:AV1", "audio:DDP5.1", "audio:EAC3", "audio:Atmos", "trk:GrupoTS"],
            "ripper": None,
        },
    ) == "The Mandalorian (2019) S01E01 1080p DSNP WEB-DL AV1 DDP5.1 Atmos SPANiSH-GrupoTS"

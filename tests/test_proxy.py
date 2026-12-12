"""End-to-end integration tests for services/mularr-proxy (mocked Radarr/Sonarr/Mularr)."""
import pathlib
import sys
import xml.etree.ElementTree as ET
import httpx
import pytest
from fastapi.testclient import TestClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
MODELS_DIR = ROOT / "models"
sys.path.insert(0, str(SRC_DIR))

import app as proxy_app  # noqa: E402
import arr_lookup  # noqa: E402
import cache as cache_mod  # noqa: E402
import classifier as clf_mod  # noqa: E402

SAMPLE_DUNE_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:torznab="http://torznab.com/schemas/2015/feed">
  <channel>
    <title>Mularr</title>
    <item>
      <title>Dune Parte dos (2024) [Bluray 1080p][Castellano].mkv</title>
      <guid>ed2k-hash-1</guid>
      <link>http://mularr/download/1</link>
      <enclosure url="http://mularr/dl/1" length="123456" type="application/x-bittorrent"/>
      <torznab:attr name="seeders" value="10"/>
    </item>
    <item>
      <title>Dune (1984) [BluRay 1080p][Castellano].mkv</title>
      <guid>ed2k-hash-2</guid>
      <link>http://mularr/download/2</link>
    </item>
    <item>
      <title>Dune.avi</title>
      <guid>ed2k-hash-2b</guid>
      <link>http://mularr/download/2b</link>
    </item>
    <item>
      <title>Dune. La profecia 1x05 [720p][Spanish].mkv</title>
      <guid>ed2k-hash-3</guid>
      <link>http://mularr/download/3</link>
    </item>
    <item>
      <title>Frank Herbert - Dune Encyclopedia.epub</title>
      <guid>ed2k-hash-4</guid>
      <link>http://mularr/download/4</link>
    </item>
  </channel>
</rss>"""

SAMPLE_CAPS_XML = b"""<?xml version="1.0" encoding="UTF-8"?><caps><searching><search available="yes"/></searching></caps>"""


class StubClassifier:
    model_name = "stub-mmbert"
    threshold = 0.60

    def __init__(self):
        self.calls = 0

    def score_many(self, pairs, batch_size=16):
        self.calls += len(pairs)
        return [0.99 if ("parte dos" in rel.lower() or "2024" in rel) else 0.02 for _, rel in pairs]


def make_mock_client():
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/api/v3/movie" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "title": "Dune: Part Two",
                        "originalTitle": "Dune: Part Two",
                        "year": 2024,
                        "imdbId": "tt15239678",
                        "tmdbId": 693134,
                        "alternateTitles": [{"title": "Dune: Parte dos"}, {"title": "Дюна 2"}],
                    },
                    {
                        "title": "The Empty Man",
                        "originalTitle": "The Empty Man",
                        "year": 2020,
                        "imdbId": "tt5867314",
                        "tmdbId": 516632,
                        "alternateTitles": [{"title": "Mensajero del ultimo dia"}],
                    },
                    {
                        "title": "Blade Runner 2049",
                        "originalTitle": "Blade Runner 2049",
                        "year": 2017,
                        "imdbId": "tt1856101",
                        "tmdbId": 335984,
                        "alternateTitles": [],
                    },
                ],
            )
        if "/api/v3/series" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "title": "The Mandalorian",
                        "year": 2019,
                        "imdbId": "tt8111088",
                        "tvdbId": 361753,
                        "alternateTitles": [{"title": "El Mandaloriano"}],
                    }
                ],
            )
        if request.url.params.get("t") == "caps":
            return httpx.Response(200, content=SAMPLE_CAPS_XML, headers={"content-type": "application/xml"})
        return httpx.Response(200, content=SAMPLE_DUNE_XML, headers={"content-type": "application/xml"})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_proxy_live_filtering_rewrites_title_and_preserves_links(tmp_path):
    stub = StubClassifier()
    dcache = cache_mod.DecisionCache(tmp_path / "decisions.db")
    meta = arr_lookup.ArrMetadataCache("http://radarr", "k1", "http://sonarr", "k2")
    app = proxy_app.create_app(
        upstream_base="http://mularr",
        classifier=stub,
        decision_cache=dcache,
        meta_cache=meta,
        shadow_mode=False,
        http_client=make_mock_client(),
    )
    with TestClient(app) as client:
        # 1. Caps passthrough
        caps = client.get("/api?t=caps")
        assert caps.status_code == 200
        assert b"<caps>" in caps.content

        # 2. Movie search -> only Dune Parte dos (2024) kept, epub & 1x05 prefiltered, 1984 rejected
        r1 = client.get("/api?t=movie&tmdbid=693134&apikey=secret")
        assert r1.status_code == 200
        root = ET.fromstring(r1.content)
        items = root.findall("./channel/item")
        assert len(items) == 1
        assert items[0].findtext("title") == "Dune: Part Two (2024) 1080p BluRay SPANiSH"
        assert items[0].findtext("guid") == "ed2k-hash-1"
        assert items[0].findtext("link") == "http://mularr/download/1"
        assert items[0].find("enclosure").attrib["url"] == "http://mularr/dl/1"
        assert stub.calls == 2  # only 2024 and yearless Dune.avi went to model (1984 + epub + 1x05 fast-rejected!)

        # 3. Second identical search hits SQLite cache (0 new model calls!)
        r2 = client.get("/api?t=movie&tmdbid=693134&apikey=secret")
        assert r2.status_code == 200
        assert stub.calls == 2

        # 4. Health & debug endpoints
        h = client.get("/health").json()
        assert h["status"] == "ok"
        assert h["shadow_mode"] is False
        assert h["cache_entries"] == 5
        dbg = client.get("/debug/recent?limit=10").json()
        assert len(dbg["items"]) >= 4


def test_proxy_shadow_mode_does_not_alter_xml(tmp_path):
    stub = StubClassifier()
    dcache = cache_mod.DecisionCache(tmp_path / "shadow.db")
    meta = arr_lookup.ArrMetadataCache("http://radarr", "k1", "http://sonarr", "k2")
    app = proxy_app.create_app(
        upstream_base="http://mularr",
        classifier=stub,
        decision_cache=dcache,
        meta_cache=meta,
        shadow_mode=True,
        http_client=make_mock_client(),
    )
    with TestClient(app) as client:
        r = client.get("/api?t=movie&tmdbid=693134")
        assert r.status_code == 200
        assert r.content == SAMPLE_DUNE_XML  # untouched in shadow mode
        dbg = client.get("/debug/recent?limit=10").json()
        assert dbg["shadow_mode"] is True
        assert sum(1 for x in dbg["items"] if x["accepted"]) == 1
        assert sum(1 for x in dbg["items"] if not x["accepted"]) == 4


def test_proxy_with_real_onnx_model_if_present(tmp_path):
    model_dir = next(
        (MODELS_DIR / n for n in ("mmbert-mt-v15", "mmbert-ft-v12", "mmbert-ft-v8", "mmbert-ft-v6") if (MODELS_DIR / n / "model_int8.onnx").exists()),
        None,
    )
    if model_dir is None:
        pytest.skip("No trained ONNX model present locally")
    clf = clf_mod.OnnxTitleClassifier(model_dir, threads=4, threshold=0.55)
    dcache = cache_mod.DecisionCache(tmp_path / "real.db")
    meta = arr_lookup.ArrMetadataCache("http://radarr", "k1", "http://sonarr", "k2")
    app = proxy_app.create_app(
        upstream_base="http://mularr",
        classifier=clf,
        decision_cache=dcache,
        meta_cache=meta,
        shadow_mode=False,
        http_client=make_mock_client(),
    )
    with TestClient(app) as client:
        r = client.get("/api?t=movie&tmdbid=693134")
        assert r.status_code == 200
        items = ET.fromstring(r.content).findall("./channel/item")
        assert len(items) == 1
        assert items[0].findtext("title") == "Dune: Part Two (2024) 1080p BluRay SPANiSH"

    if clf.is_multitask:
        # Verify single-pass multi-task extraction of encoding, edition, audio, and ripper
        preds = clf.predict_many([
            (
                clf_mod.format_query({"type": "movie", "title": "Deadpool 2", "year": 2018}),
                "Deadpool.2.2018.UNRATED.ITA-ENG.BRRip.720p.x264-HD4ME.mkv",
            ),
            (
                clf_mod.format_query({"type": "movie", "title": "Dune: Part Two", "year": 2024}),
                "Dune.Part.Two.2024.IMAX.2160p.BluRay.DV.HDR10.10bit.AV1.DDP5.1.Atmos-RAV1NE.mkv",
            ),
        ])
        assert preds[0]["prob"] >= 0.90
        assert "codec:x264" in preds[0]["attrs"]
        assert "ed:Unrated" in preds[0]["attrs"]
        assert preds[0]["ripper"] == "HD4ME"
        assert preds[1]["prob"] >= 0.90
        assert {"codec:AV1", "ed:IMAX", "hdr:DV", "hdr:HDR10", "bit:10bit", "audio:DDP5.1", "audio:Atmos"}.issubset(set(preds[1]["attrs"]))
        assert preds[1]["ripper"] == "RAV1NE"


@pytest.mark.parametrize(
    "params,expected_type,expected_title,expected_year,expected_s,expected_e",
    [
        (
            {"t": "search", "cat": "2000,2010,2020,2030,2040", "q": "Empty Man 2020"},
            "movie", "The Empty Man", 2020, None, None,
        ),
        (
            {"t": "search", "cat": "2000,2040", "q": "Blade Runner 2049 2017"},
            "movie", "Blade Runner 2049", 2017, None, None,
        ),
        (
            {"t": "search", "cat": "2000", "q": "Blade Runner 2049"},
            "movie", "Blade Runner 2049", 2017, None, None,
        ),
        (
            {"t": "search", "cat": "5000,5030,5040", "q": "Mandalorian S01E03"},
            "series", "The Mandalorian", 2019, 1, 3,
        ),
        (
            {"t": "search", "cat": "5000", "q": "Mandalorian S02"},
            "series", "The Mandalorian", 2019, 2, None,
        ),
    ],
)
def test_generic_torznab_search_resolution(params, expected_type, expected_title, expected_year, expected_s, expected_e):
    import asyncio
    meta = arr_lookup.ArrMetadataCache("http://radarr", "k1", "http://sonarr", "k2")

    async def _run():
        async with make_mock_client() as client:
            return await meta.resolve(params, client)

    got = asyncio.run(_run())
    assert got is not None
    assert got["type"] == expected_type
    assert got["title"] == expected_title
    assert got["year"] == expected_year
    if expected_type == "series":
        assert got["season"] == expected_s
        assert got["episode"] == expected_e


def test_proxy_generic_t_search_scores_and_logs(tmp_path):
    stub = StubClassifier()
    dcache = cache_mod.DecisionCache(tmp_path / "tsearch.db")
    meta = arr_lookup.ArrMetadataCache("http://radarr", "k1", "http://sonarr", "k2")
    app = proxy_app.create_app(
        upstream_base="http://mularr",
        classifier=stub,
        decision_cache=dcache,
        meta_cache=meta,
        shadow_mode=True,
        http_client=make_mock_client(),
    )
    with TestClient(app) as client:
        r = client.get("/api/as-torznab-indexer?t=search&cat=2000,2010,2040&q=Dune+Part+Two+2024")
        assert r.status_code == 200
        dbg = client.get("/debug/recent?limit=10").json()
        assert len(dbg["items"]) == 5
        assert dbg["items"][0]["wanted"] == "movie:Dune: Part Two(2024)"

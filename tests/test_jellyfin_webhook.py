"""Jellyfin webhook admission against real media, HTTP, and the Subgen queue."""

import importlib.util
import json
import logging
import shutil
import sys
import threading
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from tests.test_probe_cache import _make, real_ffmpeg


@contextmanager
def _load_app(settings=None):
    # Isolate the app with transcription workers paused so jobs stay in the real queue.
    spec = importlib.util.spec_from_file_location(
        "subgen_jellyfin_test", Path(__file__).resolve().parents[1] / "subgen.py"
    )
    app_module = importlib.util.module_from_spec(spec)
    root = logging.getLogger()
    level = root.level
    filters = {handler: handler.filters.copy() for handler in root.handlers}
    with pytest.MonkeyPatch.context() as env:
        env.setenv("CONCURRENT_TRANSCRIPTIONS", "0")
        for mode in ("NEXT_EPISODE", "SEASON", "SERIES"):
            env.delenv(f"QUEUE_{mode}", raising=False)
            env.delenv(f"PLEX_QUEUE_{mode}", raising=False)
        for name, value in (settings or {}).items():
            env.setenv(name, value)
        env.setitem(sys.modules, spec.name, app_module)
        env.setitem(sys.modules, "ffmpeg", real_ffmpeg)
        try:
            spec.loader.exec_module(app_module)
        finally:
            root.setLevel(level)
            for handler, originals in filters.items():
                handler.filters[:] = originals
        yield app_module


@pytest.fixture(scope="module")
def jellyfin_app():
    with _load_app() as app_module:
        yield app_module


@pytest.fixture
def jellyfin(jellyfin_app, monkeypatch, tmp_path):
    app_module = jellyfin_app
    _make(tmp_path / "s01e01.mkv")
    episodes = []
    for episode, season in (("s01e01", "s01"), ("s01e02", "s01"), ("s01e03", "s01"), ("s02e01", "s02")):
        if episode != "s01e01":
            shutil.copyfile(tmp_path / "s01e01.mkv", tmp_path / f"{episode}.mkv")
        episodes.append({
            "Id": episode, "Type": "Episode", "Path": f"/jellyfin/media/{episode}.mkv",
            "SeriesId": "series", "SeasonId": season,
            "ParentIndexNumber": int(season[1:]), "IndexNumber": int(episode[-2:]),
        })
    movie = {"Id": "movie", "Type": "Movie", "Path": "/jellyfin/media/movie.mkv"}

    class JellyfinAPI(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if self.headers.get("Authorization") != "MediaBrowser Token=test-token":
                self.send_error(401)
                return
            if url.path == "/Users":
                result = [
                    {"Id": "viewer", "Policy": {"IsAdministrator": False}},
                    {"Id": "admin", "Policy": {"IsAdministrator": True}},
                ]
            elif url.path.startswith("/Users/admin/Items/"):
                if not self.server.legacy_item_route:
                    self.send_error(404)
                    return
                result = self.server.items.get(PurePosixPath(url.path).name)
            elif url.path.startswith("/Items/"):
                if parse_qs(url.query).get("userId") != ["admin"]:
                    self.send_error(400)
                    return
                result = self.server.items.get(PurePosixPath(url.path).name)
            elif url.path == "/Shows/series/Episodes":
                params = parse_qs(url.query)
                self.server.listings += 1
                if self.server.listing_fails:
                    self.send_error(503)
                    return
                if params.get("userId") != ["admin"] or params.get("fields") != ["Path"]:
                    self.send_error(400)
                    return
                listed = [
                    {**episode, "Path": None} if episode["Id"] in self.server.hidden_paths else episode
                    for episode in self.server.episodes
                ]
                result = {"Items": listed}
            else:
                result = None
            if result is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

        def log_message(self, format, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), JellyfinAPI) as server:
        server.items = {item["Id"]: item for item in [*episodes, movie]}
        server.episodes = episodes
        server.listings = 0
        server.listing_fails = False
        server.hidden_paths = set()
        server.legacy_item_route = True
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            monkeypatch.setattr(app_module, "jellyfinserver", f"http://127.0.0.1:{server.server_port}")
            monkeypatch.setattr(app_module, "jellyfintoken", "test-token")
            monkeypatch.setattr(app_module, "procmediaonplay", True)
            monkeypatch.setattr(app_module, "procaddedmedia", True)
            monkeypatch.setattr(app_module, "use_path_mapping", True)
            monkeypatch.setattr(app_module, "path_mapping_from", "/jellyfin/media")
            monkeypatch.setattr(app_module, "path_mapping_to", str(tmp_path))
            monkeypatch.setattr(app_module, "skip_if_target_subtitle_exists", True)
            monkeypatch.setattr(app_module, "task_queue", app_module.DeduplicatedQueue())
            yield app_module, server
        finally:
            server.shutdown()
            thread.join()


def _post(app_module, item="s01e02", event="PlaybackStart"):
    with closing(TestClient(app_module.app)) as client:
        response = client.post(
            "/jellyfin", headers={"User-Agent": "Jellyfin-Server/10.0"},
            json={"NotificationType": event, "ItemId": item},
        )
    assert response.status_code == 200


def _jobs(app_module):
    jobs = []
    while not app_module.task_queue.empty():
        job = app_module.task_queue.get_nowait()
        episode = Path(job["path"]).stem
        assert job["jellyfin_item_id"] == episode
        assert job["jellyfin_server"] == app_module.jellyfinserver
        assert job["jellyfin_token"] == app_module.jellyfintoken
        app_module.task_queue.mark_done(job)
        app_module.task_queue.task_done()
        jobs.append(episode)
    return jobs


@pytest.mark.parametrize("modes,event,trigger,expected", [
    pytest.param((), "PlaybackStart", "s01e02", ["s01e02"], id="defaults-off"),
    pytest.param(("season",), "PlaybackStart", "s01e02", ["s01e02", "s01e03"], id="season"),
    pytest.param(("series",), "ItemAdded", "s01e02", ["s01e02", "s01e03", "s02e01"], id="series"),
    pytest.param(("next_episode",), "PlaybackStart", "s01e02", ["s01e02", "s01e03"], id="next"),
    pytest.param(("next_episode",), "PlaybackStart", "s01e03", ["s01e03", "s02e01"], id="next-season"),
    pytest.param(("next_episode",), "PlaybackStart", "s02e01", ["s02e01"], id="no-next"),
    pytest.param(("season", "series", "next_episode"), "PlaybackStart", "s01e02",
                 ["s01e02", "s01e03"], id="season-precedence"),
])
def test_jellyfin_scope(jellyfin, monkeypatch, modes, event, trigger, expected):
    app_module, server = jellyfin
    for mode in modes:
        monkeypatch.setattr(app_module, f"queue_{mode}", True)
    _post(app_module, trigger, event)
    assert _jobs(app_module) == expected
    assert server.listings == (1 if modes else 0)


def test_jellyfin_skips_subtitled_episode_and_deduplicates(jellyfin, monkeypatch, tmp_path):
    app_module, _ = jellyfin
    monkeypatch.setattr(app_module, "queue_season", True)
    (tmp_path / "s01e03.en.srt").write_text("1\n00:00:00,000 --> 00:00:00,500\nhi\n")
    _post(app_module)
    _post(app_module)
    assert _jobs(app_module) == ["s01e02"]


@pytest.mark.parametrize("queue_season", [False, True])
def test_jellyfin_keeps_specials_in_aired_order(jellyfin, monkeypatch, tmp_path, queue_season):
    app_module, server = jellyfin
    shutil.copyfile(tmp_path / "s01e01.mkv", tmp_path / "s00e01.mkv")
    special = {
        **server.items["s01e01"], "Id": "s00e01", "Path": "/jellyfin/media/s00e01.mkv",
        "SeasonId": "s00", "ParentIndexNumber": 0,
    }
    server.episodes.insert(2, special)
    monkeypatch.setattr(app_module, "queue_season", queue_season)
    monkeypatch.setattr(app_module, "queue_next_episode", True)
    _post(app_module)
    assert _jobs(app_module) == (["s01e02", "s00e01", "s01e03"] if queue_season else ["s01e02", "s00e01"])


@pytest.mark.parametrize("queue_season", [False, True])
def test_jellyfin_next_from_alternate_version(jellyfin, monkeypatch, tmp_path, queue_season):
    app_module, server = jellyfin
    shutil.copyfile(tmp_path / "s01e03.mkv", tmp_path / "s01e03-4k.mkv")
    server.items["s01e03-4k"] = {
        **server.items["s01e03"], "Id": "s01e03-4k", "Path": "/jellyfin/media/s01e03-4k.mkv",
        "MediaSources": [{"Id": "s01e03-4k"}, {"Id": "s01e03"}],
    }
    monkeypatch.setattr(app_module, "queue_season", queue_season)
    monkeypatch.setattr(app_module, "queue_next_episode", True)
    _post(app_module, "s01e03-4k")
    assert _jobs(app_module) == ["s01e03-4k", "s02e01"]


def test_jellyfin_next_skips_episode_without_path(jellyfin, monkeypatch):
    app_module, server = jellyfin
    server.hidden_paths = {"s01e03"}
    monkeypatch.setattr(app_module, "queue_next_episode", True)
    _post(app_module, "s01e02")
    assert _jobs(app_module) == ["s01e02"]


def test_jellyfin_season_and_next_cross_season(jellyfin, monkeypatch):
    app_module, _ = jellyfin
    monkeypatch.setattr(app_module, "queue_season", True)
    monkeypatch.setattr(app_module, "queue_next_episode", True)
    _post(app_module, "s01e03")
    assert _jobs(app_module) == ["s01e03", "s02e01"]


def test_jellyfin_item_lookup_falls_back_to_item_route(jellyfin, monkeypatch):
    app_module, server = jellyfin
    server.legacy_item_route = False
    monkeypatch.setattr(app_module, "queue_next_episode", True)
    _post(app_module, "s01e02")
    assert _jobs(app_module) == ["s01e02", "s01e03"]


def test_jellyfin_non_episode_queues_only_trigger(jellyfin, monkeypatch, tmp_path):
    app_module, _ = jellyfin
    _make(tmp_path / "movie.mkv")
    monkeypatch.setattr(app_module, "queue_series", True)
    _post(app_module, "movie")
    assert _jobs(app_module) == ["movie"]


def test_jellyfin_episode_list_error_keeps_trigger(jellyfin, monkeypatch, caplog):
    app_module, server = jellyfin
    server.listing_fails = True
    monkeypatch.setattr(app_module, "queue_series", True)
    with caplog.at_level(logging.WARNING):
        _post(app_module)
    assert _jobs(app_module) == ["s01e02"]
    assert len(caplog.records) == 1
    assert "Jellyfin" in caplog.text and "503" in caplog.text


@pytest.mark.parametrize("settings,expected", [
    ({"QUEUE_{}": "True"}, True),
    ({"PLEX_QUEUE_{}": "True"}, True),
    ({"QUEUE_{}": "False", "PLEX_QUEUE_{}": "True"}, False),
])
def test_queue_settings_read_from_env(settings, expected):
    modes = ("NEXT_EPISODE", "SEASON", "SERIES")
    with _load_app({name.format(mode): value for name, value in settings.items() for mode in modes}) as app_module:
        assert [app_module.queue_next_episode, app_module.queue_season, app_module.queue_series] == [expected] * 3

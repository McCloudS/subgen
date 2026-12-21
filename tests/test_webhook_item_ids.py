"""A webhook's item ID must not choose which media server endpoint subgen calls.

Each test posts to the real webhook route, or calls the real refresh function, against a local HTTP
server that stands in for Plex or Jellyfin and records the requests it receives.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

import subgen


@pytest.fixture
def media_server():
    """A local HTTP server; .requests holds (method, path, headers) of every request it got."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.command, self.path, dict(self.headers)))
            body = b"{}"
            if self.path == "/Users":
                body = json.dumps([{"Id": "admin", "Policy": {"IsAdministrator": True}}]).encode()
            self.send_response(200 if self.path == "/Users" else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_PUT = do_POST = do_GET

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests = seen
    server.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(5)


def _plex(rating_key):
    payload = {"event": "media.play", "Metadata": {"ratingKey": rating_key}}
    return TestClient(subgen.app).post("/plex", data={"payload": json.dumps(payload)},
                                       headers={"User-Agent": "PlexMediaServer/1.0"})


def _jellyfin(item_id):
    return TestClient(subgen.app, raise_server_exceptions=False).post(
        "/jellyfin", json={"NotificationType": "PlaybackStart", "file": "", "ItemId": item_id},
        headers={"User-Agent": "Jellyfin-Server/10.10"})


def test_normal_item_ids_reach_the_item_endpoints(media_server, monkeypatch):
    """Control: the stub sees the documented endpoints for ordinary IDs."""
    monkeypatch.setattr(subgen, "procmediaonplay", True)
    monkeypatch.setattr(subgen, "plexserver", media_server.url)
    monkeypatch.setattr(subgen, "jellyfinserver", media_server.url)
    _plex("42")
    _jellyfin("abc")
    paths = [path for _, path, _ in media_server.requests]
    assert paths == ["/library/metadata/42", "/Users", "/Users/admin/Items/abc"]


def test_plex_webhook_id_cannot_choose_another_plex_endpoint(media_server, monkeypatch):
    monkeypatch.setattr(subgen, "procmediaonplay", True)
    monkeypatch.setattr(subgen, "plexserver", media_server.url)
    monkeypatch.setattr(subgen, "plextoken", "test-plex-token")
    _plex("../../:/scrobble?identifier=com.plexapp.plugins.library&key=5")
    escaped = [path for _, path, headers in media_server.requests
               if headers.get("X-Plex-Token") == "test-plex-token" and not path.startswith("/library/metadata/")]
    assert escaped == [], f"subgen sent its Plex token to an endpoint the webhook caller chose: {escaped}"


def test_jellyfin_webhook_id_cannot_choose_another_jellyfin_endpoint(media_server, monkeypatch):
    monkeypatch.setattr(subgen, "procmediaonplay", True)
    monkeypatch.setattr(subgen, "jellyfinserver", media_server.url)
    monkeypatch.setattr(subgen, "jellyfintoken", "test-jellyfin-token")
    _jellyfin("../../../System/Logs")
    escaped = [path for _, path, headers in media_server.requests
               if "test-jellyfin-token" in headers.get("Authorization", "")
               and path != "/Users" and not path.startswith("/Users/admin/Items/")]
    assert escaped == [], f"subgen sent its Jellyfin token to an endpoint the webhook caller chose: {escaped}"


@pytest.mark.parametrize("item_id", ["..", "../../:/prefs", "42?a=b", "42#", "42/children", "%2e%2e", "", "42\n"])
@pytest.mark.parametrize("call", ["refresh_plex_metadata", "refresh_jellyfin_metadata",
                                  "get_plex_file_name", "get_jellyfin_file_name"])
def test_invalid_item_id_sends_no_request(media_server, call, item_id):
    """Also covers refreshes, whose IDs can come from a restored queue file."""
    with pytest.raises(ValueError, match="Invalid media item ID"):
        getattr(subgen, call)(item_id, media_server.url, "test-token")
    assert media_server.requests == []


def test_next_episode_lookup_with_invalid_id_sends_no_request(media_server, monkeypatch):
    monkeypatch.setattr(subgen, "plexserver", media_server.url)
    assert subgen.get_next_plex_episode("../../:/prefs") is None
    assert media_server.requests == []


def test_refresh_with_normal_ids_reaches_the_refresh_endpoints(media_server):
    for call, item_id in ((subgen.refresh_plex_metadata, 42),
                          (subgen.refresh_jellyfin_metadata, "00112233-4455-6677-8899-aabbccddeeff")):
        with pytest.raises(Exception, match="404"):  # the stub answers 404 to everything but /Users
            call(item_id, media_server.url, "test-token")
    assert [(method, path) for method, path, _ in media_server.requests] == [
        ("PUT", "/library/metadata/42/refresh"),
        ("POST", "/Items/00112233-4455-6677-8899-aabbccddeeff/Refresh?MetadataRefreshMode=FullRefresh"),
    ]

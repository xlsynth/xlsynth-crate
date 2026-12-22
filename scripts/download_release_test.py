# SPDX-License-Identifier: Apache-2.0

"""Exercise the release downloader against a server with scripted responses."""

import gzip
import hashlib
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import download_release


def checksum(payload):
    return hashlib.sha256(payload).hexdigest().encode("ascii") + b"  release-asset\n"


@contextmanager
def release_server(replies):
    """Serve each (path, body[, declared length]) and check the request sequence."""
    requests_seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            index = len(requests_seen)
            requests_seen.append((self.path, self.headers.get("Accept-Encoding")))
            if index >= len(replies) or self.path != replies[index][0]:
                self.send_error(404)
                return
            _, body, *declared_length = replies[index]
            self.send_response(200)
            self.send_header(
                "Content-Length", declared_length[0] if declared_length else len(body)
            )
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}
        )
        thread.start()
        try:
            yield "http://127.0.0.1:{}".format(server.server_port)
        finally:
            server.shutdown()
            thread.join()
    assert requests_seen == [(reply[0], "identity") for reply in replies]


@pytest.fixture(autouse=True)
def local_requests(monkeypatch):
    monkeypatch.delenv("GH_PAT", raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(download_release.time, "sleep", lambda _delay: None)


def test_bad_gzipped_dso_retried_before_install(tmp_path):
    filename = "libxls-rocky8.so.gz"
    asset = "/" + filename
    compressed = gzip.compress(b"verified DSO")
    digest = checksum(compressed)
    (tmp_path / "lib").mkdir()
    with release_server(
        [
            (asset + ".sha256", digest),
            (asset, gzip.compress(b"wrong DSO")),
            (asset + ".sha256", digest),
            (asset, compressed),
        ]
    ) as url:
        download_release.high_integrity_download(
            url, filename, str(tmp_path), 2, output_filename="lib/libxls.so.gz"
        )
    assert (tmp_path / "lib" / "libxls.so").read_bytes() == b"verified DSO"


def test_truncated_gzip_never_leaves_a_reusable_dso(tmp_path):
    filename = "libxls-rocky8.so.gz"
    asset = "/" + filename
    payload = b"library bytes" * 8192
    compressed = gzip.compress(payload)
    truncated = compressed[:-8]
    with release_server(
        [
            (asset + ".sha256", checksum(truncated)),
            (asset, truncated),
            (asset + ".sha256", checksum(compressed)),
            (asset, compressed),
        ]
    ) as url:
        with pytest.raises(EOFError):
            download_release.high_integrity_download(url, filename, str(tmp_path), 1)
        assert not (tmp_path / "libxls-rocky8.so").exists()
        download_release.high_integrity_download(url, filename, str(tmp_path), 1)
    assert (tmp_path / "libxls-rocky8.so").read_bytes() == payload


def test_exhausted_checksum_retries_preserve_installed_binary(tmp_path):
    installed = tmp_path / "opt_main"
    installed.write_bytes(b"previous installation")
    filename = "opt_main-rocky8"
    asset = "/" + filename
    digest = checksum(b"expected release")
    wrong = b"wrong release"
    with release_server([(asset + ".sha256", digest), (asset, wrong)] * 2) as url:
        with pytest.raises(ValueError) as exc:
            download_release.high_integrity_download(
                url, filename, str(tmp_path), 2, is_binary=True, platform="rocky8"
            )
    assert hashlib.sha256(b"expected release").hexdigest() in str(exc.value)
    assert hashlib.sha256(wrong).hexdigest() in str(exc.value)
    assert installed.read_bytes() == b"previous installation"
    assert list(tmp_path.iterdir()) == [installed]


@pytest.mark.parametrize(
    "first_checksum",
    [
        (b"<html>upstream error</html>",),
        (checksum(b"tool"), len(checksum(b"tool")) + 10),
        (checksum(b"tool") + b"x" * 4096,),
    ],
    ids=["malformed", "truncated-after-digest", "oversized"],
)
def test_invalid_checksum_response_refetched(tmp_path, first_checksum):
    payload = b"tool"
    with release_server(
        [
            ("/tool.sha256", *first_checksum),
            ("/tool.sha256", checksum(payload)),
            ("/tool", payload),
        ]
    ) as url:
        download_release.high_integrity_download(url, "tool", str(tmp_path), 2)
    assert (tmp_path / "tool").read_bytes() == payload


def test_truncated_response_retried(tmp_path):
    payload = b"complete tool"
    digest = checksum(payload)
    with release_server(
        [
            ("/tool.sha256", digest),
            ("/tool", payload[:4], len(payload)),
            ("/tool.sha256", digest),
            ("/tool", payload),
        ]
    ) as url:
        download_release.high_integrity_download(url, "tool", str(tmp_path), 2)
    assert (tmp_path / "tool").read_bytes() == payload

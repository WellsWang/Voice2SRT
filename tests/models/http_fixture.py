"""Small local HTTP server used by installer tests (no external network)."""

from __future__ import annotations

import hashlib
import socket
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import parse_qs, unquote, urlparse

from voice2srt.models.sources import RemoteFile

ResponderResult = tuple[int, dict[str, str], bytes] | tuple[int, dict[str, str], bytes, bool] | None


@dataclass(frozen=True)
class RequestRecord:
    index: int
    source: str
    repo: str
    revision: str
    path: str
    range_header: str | None


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        owner: "LocalModelServer" = self.server.owner  # type: ignore[attr-defined]
        parsed = urlparse(self.path)
        decoded_path = unquote(parsed.path)
        source = repo = revision = file_path = None

        if decoded_path.startswith("/api/v1/models/") and decoded_path.endswith("/repo"):
            source = "modelscope"
            repo = decoded_path[len("/api/v1/models/") : -len("/repo")]
            query = parse_qs(parsed.query)
            revision = query.get("Revision", [""])[0]
            file_path = query.get("FilePath", [""])[0]
        elif "/resolve/" in decoded_path:
            source = "huggingface"
            left, right = decoded_path.lstrip("/").split("/resolve/", 1)
            repo = left
            revision, _, file_path = right.partition("/")

        if not (source and repo and revision and file_path):
            self._send_raw(404, {"Content-Length": "9"}, b"not found")
            return

        record = RequestRecord(
            index=owner._next_index,
            source=source,
            repo=repo,
            revision=revision,
            path=file_path,
            range_header=self.headers.get("Range"),
        )
        owner._next_index += 1
        owner.requests.append(record)

        if owner.responder is not None:
            result = owner.responder(record)
            if result is not None:
                if len(result) == 4:
                    status, headers, body, truncate = result
                else:
                    status, headers, body = result
                    truncate = False
                self._send_raw(status, dict(headers), body, truncate=bool(truncate))
                return

        data = owner.files.get((repo, revision, file_path))
        if data is None:
            self._send_raw(404, {"Content-Length": "9"}, b"not found")
            return
        self._send_file(data, record.range_header)

    def _send_file(self, data: bytes, range_header: str | None) -> None:
        total = len(data)
        status = 200
        headers: dict[str, str] = {
            "Content-Type": "application/octet-stream",
            "Accept-Ranges": "bytes",
        }
        body = data
        if range_header and range_header.startswith("bytes="):
            start_text, _, end_text = range_header[len("bytes=") :].partition("-")
            try:
                start = int(start_text)
                end = int(end_text) if end_text else total - 1
            except ValueError:
                self._send_raw(416, {"Content-Length": "0"}, b"")
                return
            if start >= total:
                self._send_raw(
                    416,
                    {"Content-Range": f"bytes */{total}", "Content-Length": "0"},
                    b"",
                )
                return
            end = min(end, total - 1)
            body = data[start : end + 1]
            status = 206
            headers["Content-Range"] = f"bytes {start}-{end}/{total}"
        headers["Content-Length"] = str(len(body))
        self._send_raw(status, headers, body)

    def _send_raw(
        self,
        status: int,
        headers: dict[str, str],
        body: bytes,
        *,
        truncate: bool = False,
    ) -> None:
        self.send_response(status)
        headers = dict(headers)
        headers.setdefault("Content-Type", "application/octet-stream")
        if "Content-Length" not in headers and not truncate:
            headers["Content-Length"] = str(len(body))
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        if body:
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except OSError:
                pass
        if truncate:
            self.close_connection = True
            try:
                self.connection.shutdown(socket.SHUT_WR)
            except OSError:
                pass


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class LocalModelServer:
    """Serves ModelScope-style and Hugging Face-style file URLs on localhost."""

    def __init__(self) -> None:
        self.files: dict[tuple[str, str, str], bytes] = {}
        self.requests: list[RequestRecord] = []
        self.responder: Callable[[RequestRecord], ResponderResult] | None = None
        self._next_index = 0
        self._httpd = _HTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.owner = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def add_file(self, repo: str, revision: str, path: str, data: bytes | str) -> bytes:
        payload = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        self.files[(repo, revision, path)] = payload
        return payload

    def lister(self, repo: str, revision: str) -> list[RemoteFile]:
        files: list[RemoteFile] = []
        for (file_repo, file_revision, path), data in self.files.items():
            if file_repo == repo and file_revision == revision:
                files.append(
                    RemoteFile(path=path, size=len(data), sha256=hashlib.sha256(data).hexdigest())
                )
        return sorted(files, key=lambda f: f.path)

    def requests_for(self, source: str) -> list[RequestRecord]:
        return [record for record in self.requests if record.source == source]

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

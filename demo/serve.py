"""Serve the local demo and forward requests to a Parallax API."""

from __future__ import annotations

import argparse
import json
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
ASSETS = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/welcome.css": ("welcome.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/api.js": ("api.js", "text/javascript"),
    "/evidence-results.js": ("evidence-results.js", "text/javascript"),
    "/pdf-preview.js": ("pdf-preview.js", "text/javascript"),
    "/welcome-scroll.js": ("welcome-scroll.js", "text/javascript"),
}
GET_ENDPOINTS = {"/health", "/metrics"}
POST_ENDPOINTS = {"/ingest", "/retrieve", "/chat"}
MAX_REQUEST_BYTES = 64 * 1024 * 1024


def serve(upstream: str, port: int) -> None:
    target = urlsplit(upstream)
    if target.scheme not in {"http", "https"} or not target.hostname or target.username or target.query or target.fragment:
        raise SystemExit("--api must be an HTTP(S) URL without credentials, a query, or a fragment")
    connection_type = HTTPSConnection if target.scheme == "https" else HTTPConnection

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def error(self, status: int, detail: str) -> None:
            self.reply(status, json.dumps({"detail": detail}).encode(), "application/json")

        def forward(self, endpoint: str, body: bytes | None = None) -> None:
            headers = {"Accept": "application/json"}
            if body is not None:
                headers["Content-Type"] = self.headers.get("Content-Type", "application/octet-stream")
            connection = connection_type(target.hostname, port=target.port, timeout=600)
            try:
                connection.request(self.command, target.path.rstrip("/") + endpoint, body=body, headers=headers)
                response = connection.getresponse()
                data = response.read()
            except (OSError, HTTPException) as error:
                self.error(502, f"Could not reach Parallax at {upstream}: {error}")
                return
            finally:
                connection.close()
            self.reply(response.status, data, response.getheader("Content-Type", "application/json"))

        def do_GET(self) -> None:
            if self.path in ASSETS:
                filename, mime = ASSETS[self.path]
                self.reply(200, (ROOT / filename).read_bytes(), f"{mime}; charset=utf-8")
            elif self.path.startswith("/api/") and self.path[4:] in GET_ENDPOINTS:
                self.forward(self.path[4:])
            else:
                self.error(404, "Page not found")

        def do_POST(self) -> None:
            endpoint = self.path[4:]
            if not self.path.startswith("/api/") or endpoint not in POST_ENDPOINTS:
                self.error(404, "Endpoint not found")
                return
            origin = self.headers.get("Origin")
            if origin and origin != f"http://{self.headers.get('Host')}":
                self.error(403, "Open the demo locally to send requests")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.error(400, "Invalid request length")
                return
            if length <= 0 or length > MAX_REQUEST_BYTES:
                self.error(413, "Send a nonempty request smaller than 64 MiB")
                return
            self.forward(endpoint, self.rfile.read(length))

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Parallax demo at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://localhost:8000", help="Base URL for the running Parallax API")
    parser.add_argument("--port", type=int, default=8080, help="Local port for the demo")
    args = parser.parse_args()
    serve(args.api, args.port)

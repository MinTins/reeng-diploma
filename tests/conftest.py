"""Спільні фікстури: іграшковий проєкт, тимчасові міні-проєкти, локальний HTTP-сервер."""

from __future__ import annotations

import json
import shutil
import subprocess
import textwrap
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

TOY = Path(__file__).resolve().parents[1] / "examples" / "toy_shop"


@pytest.fixture
def toy_copy(tmp_path: Path) -> Path:
    dst = tmp_path / "toy_shop"
    shutil.copytree(TOY, dst, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    return dst


def write_project(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return root


@pytest.fixture
def mini(tmp_path: Path):
    """Фабрика міні-проєктів: mini({"src/pkg/m.py": "...", "tests/test_m.py": "..."})."""

    def make(files: dict[str, str], name: str = "proj") -> Path:
        root = tmp_path / name
        root.mkdir(exist_ok=True)
        (root / "pytest.ini").write_text("[pytest]\npythonpath = src\ntestpaths = tests\n", encoding="utf-8")
        return write_project(root, files)

    return make


def init_git(root: Path) -> None:
    def g(*a: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a],
                       cwd=root, check=True, capture_output=True)

    g("init", "-q")
    g("add", "-A")
    g("commit", "-q", "-m", "init")


@contextmanager
def http_server(handler):
    """Локальний сервер: handler(method, path, headers, body) -> (status, dict). Повертає (base_url, журнал запитів)."""
    log: list[dict] = []

    class H(BaseHTTPRequestHandler):
        def _do(self, method: str) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n).decode("utf-8") if n else ""
            log.append({"method": method, "path": self.path, "headers": dict(self.headers), "body": body})
            status, payload = handler(method, self.path, dict(self.headers), body)
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            self._do("GET")

        def do_POST(self):  # noqa: N802
            self._do("POST")

        def log_message(self, *a):  # тиха робота
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", log
    finally:
        srv.shutdown()
        srv.server_close()

"""Клієнт SonarQube Cloud (REST API) і запуск сканера.

УВАГА: модуль перевірено лише на імітованому сервері (tests/test_sonar.py). З реальним
SonarQube Cloud його слід перевірити скриптом scripts/sonar_smoke.py зі своїм токеном.
"""

from __future__ import annotations

import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Sequence

import requests

from .models import Issue

_EFFORT = re.compile(r"^\s*(?:(\d+)\s*d)?\s*(?:(\d+)\s*h)?\s*(?:(\d+)\s*min)?\s*$")


def parse_effort(value: str | None) -> float:
    """«1h30min» → 90; Sonar вважає добу 8 годинами. Порожнє значення → 0."""
    if not value:
        return 0.0
    m = _EFFORT.match(value)
    if not m:
        return 0.0
    d, h, mi = (int(x) if x else 0 for x in m.groups())
    return float(d * 8 * 60 + h * 60 + mi)


class SonarClient:
    def __init__(self, token: str, organization: str, project_key: str,
                 base_url: str = "https://sonarcloud.io", session: requests.Session | None = None,
                 timeout: float = 60.0):
        self.token = token
        self.organization = organization
        self.project_key = project_key
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self.timeout = timeout

    def _get(self, path: str, params: dict) -> dict:
        r = self.session.get(self.base_url + path, params=params, auth=(self.token, ""), timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def search_issues(self, *, branch: str | None = None, pull_request: str | None = None,
                      resolved: bool = False, languages: str = "py", page_size: int = 500,
                      types: Sequence[str] = ("CODE_SMELL", "BUG", "VULNERABILITY")) -> list[Issue]:
        params: dict = {
            "componentKeys": self.project_key, "organization": self.organization,
            "resolved": str(resolved).lower(), "languages": languages,
            "types": ",".join(types), "ps": page_size,
        }
        if branch:
            params["branch"] = branch
        if pull_request:
            params["pullRequest"] = pull_request
        out: list[Issue] = []
        page = 1
        while True:
            data = self._get("/api/issues/search", {**params, "p": page})
            for it in data.get("issues", []):
                comp = it.get("component", "")
                file = comp.split(":", 1)[1] if ":" in comp else comp
                tr = it.get("textRange") or {}
                out.append(Issue(
                    key=it["key"], rule=it.get("rule", ""), file=file,
                    line=it.get("line") or tr.get("startLine"), end_line=tr.get("endLine"),
                    message=it.get("message", ""), effort_min=parse_effort(it.get("effort") or it.get("debt")),
                ))
            paging = data.get("paging", {})
            total = int(paging.get("total", len(out)))
            if len(out) >= total or not data.get("issues") or page * page_size >= 10_000:
                break
            page += 1
        return out

    def measures(self, metric_keys: Sequence[str] = ("sqale_index", "code_smells", "bugs", "ncloc", "coverage"),
                 *, branch: str | None = None) -> dict[str, float]:
        params = {"component": self.project_key, "metricKeys": ",".join(metric_keys)}
        if branch:
            params["branch"] = branch
        data = self._get("/api/measures/component", params)
        out: dict[str, float] = {}
        for m in data.get("component", {}).get("measures", []):
            try:
                out[m["metric"]] = float(m["value"])
            except (KeyError, ValueError):
                continue
        return out

    def wait_for_task(self, task_id: str, timeout: float = 300.0, poll: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = self._get("/api/ce/task", {"id": task_id}).get("task", {}).get("status")
            if status == "SUCCESS":
                return True
            if status in ("FAILED", "CANCELED"):
                return False
            time.sleep(poll)
        return False


class SonarScanner:
    """Обгортка над sonar-scanner (CLI має бути встановлений і доступний у PATH)."""

    def __init__(self, client: SonarClient, binary: str = "sonar-scanner", sources: str = "src",
                 extra: Sequence[str] = ()):
        self.client = client
        self.binary = binary
        self.sources = sources
        self.extra = tuple(extra)

    def scan(self, root: Path, branch: str) -> str | None:
        """Запускає аналіз; повертає id задачі Compute Engine (з .scannerwork/report-task.txt)."""
        c = self.client
        cmd = [
            self.binary, f"-Dsonar.projectKey={c.project_key}", f"-Dsonar.organization={c.organization}",
            f"-Dsonar.host.url={c.base_url}", f"-Dsonar.token={c.token}", f"-Dsonar.sources={self.sources}",
            f"-Dsonar.branch.name={branch}", *self.extra,
        ]
        r = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f"sonar-scanner завершився з кодом {r.returncode}: {r.stderr[-500:]}")
        report = Path(root) / ".scannerwork" / "report-task.txt"
        if report.exists():
            for line in report.read_text(encoding="utf-8").splitlines():
                if line.startswith("ceTaskId="):
                    return line.split("=", 1)[1].strip()
        return None


class SonarProvider:
    """QualityProvider поверх SonarQube Cloud: сканує копію проєкту в окремій гілці й читає зауваження."""

    def __init__(self, client: SonarClient, scanner: SonarScanner, wait_timeout: float = 600.0):
        self.client = client
        self.scanner = scanner
        self.wait_timeout = wait_timeout

    def issues(self, root: Path) -> list[Issue]:
        branch = f"reeng-{uuid.uuid4().hex[:8]}"
        task = self.scanner.scan(Path(root), branch)
        if task and not self.client.wait_for_task(task, timeout=self.wait_timeout):
            raise RuntimeError("аналіз SonarQube Cloud не завершився успішно")
        return self.client.search_issues(branch=branch)

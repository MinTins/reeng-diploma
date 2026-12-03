"""Перевірка клієнта SonarQube Cloud на справжньому проєкті (потрібен власний токен).

    export SONAR_TOKEN=...            # токен із https://sonarcloud.io/account/security
    python scripts/sonar_smoke.py --organization my-org --project my-org_my-project [--branch main]
    python scripts/sonar_smoke.py ... --scan /шлях/до/репозиторію --sources src   # ще й запустити sonar-scanner

Скрипт лише читає дані (і, за ``--scan``, запускає сканер у гілці ``reeng-smoke``). Токен у вивід не потрапляє.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

from reeng.sonar import SonarClient, SonarScanner


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--organization", required=True)
    ap.add_argument("--project", required=True, help="ключ проєкту (project key)")
    ap.add_argument("--branch", default=None)
    ap.add_argument("--base-url", default="https://sonarcloud.io")
    ap.add_argument("--scan", type=Path, default=None, help="каталог репозиторію для запуску sonar-scanner")
    ap.add_argument("--sources", default="src")
    a = ap.parse_args()

    token = os.environ.get("SONAR_TOKEN")
    if not token:
        print("Задайте змінну середовища SONAR_TOKEN", file=sys.stderr)
        return 2
    client = SonarClient(token, a.organization, a.project, base_url=a.base_url)

    branch = a.branch
    if a.scan:
        branch = "reeng-smoke"
        task = SonarScanner(client, sources=a.sources).scan(a.scan, branch)
        print(f"сканер завершено, задача Compute Engine: {task}")
        if task:
            print("аналіз завершено успішно" if client.wait_for_task(task) else "аналіз завершився помилкою")

    issues = client.search_issues(branch=branch)
    print(f"зауважень (py): {len(issues)}; сумарна трудомісткість, хв: {sum(i.effort_min for i in issues):.0f}")
    for rule, n in Counter(i.rule for i in issues).most_common(8):
        print(f"  {n:>4}  {rule}")
    for i in issues[:5]:
        print(f"  {i.file}:{i.line}  [{i.rule}] {i.message[:80]}  ({i.effort_min:.0f} хв)")
    print("метрики:", client.measures(branch=branch))
    return 0


if __name__ == "__main__":
    sys.exit(main())

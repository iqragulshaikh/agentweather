"""Team alert (a GitHub issue) and the extra training run (workflow_dispatch).
Both need GITHUB_TOKEN and GITHUB_REPOSITORY, which exist inside GitHub Actions; elsewhere the
calls are skipped and the status says so."""
import os

import requests

API = "https://api.github.com"


def _ctx():
    return os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")


def _post(path, payload, ok_status):
    token, repo = _ctx()
    if not token or not repo:
        return "skipped (no GITHUB_TOKEN / GITHUB_REPOSITORY)"
    try:
        r = requests.post(f"{API}/repos/{repo}{path}", json=payload, timeout=20, headers={
            "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28"})
    except requests.RequestException as e:
        return f"failed ({type(e).__name__})"
    return "sent" if r.status_code == ok_status else f"failed (HTTP {r.status_code})"


def open_issue(title, body):
    return _post("/issues", {"title": title, "body": body}, 201)


def trigger_training(workflow="daily-training.yml"):
    return _post(f"/actions/workflows/{workflow}/dispatches",
                 {"ref": os.getenv("GITHUB_REF_NAME", "main"), "inputs": {"force_refresh": "true"}}, 204)

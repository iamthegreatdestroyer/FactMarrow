"""Minimal stdlib HTTP client with an on-disk cache and polite rate limiting.

Why stdlib urllib and not requests: zero third-party dependency, so the MVP runs
anywhere, and there is no chance of accidentally pulling in a client configured for
some other service. The cache makes runs reproducible and lets the test suite
replay captured fixtures with no network.

Privacy: the User-Agent is a generic client string. We NEVER put the owner's name,
email, project, or any personal data in a request, header or query — only the
public query terms the fact-check needs.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Optional

_UA = "FactMarrow-MVP/0.1 (public-health claim fact-checker; stdlib-urllib)"

# Courtesy minimum spacing between live calls to the same host (seconds).
_MIN_INTERVAL = 0.4
_last_call: Dict[str, float] = {}


def _throttle(host: str) -> None:
    now = time.time()
    last = _last_call.get(host, 0.0)
    wait = _MIN_INTERVAL - (now - last)
    if wait > 0:
        time.sleep(wait)
    _last_call[host] = time.time()


def _key(method: str, url: str, body: Optional[str]) -> str:
    h = hashlib.sha256()
    h.update(method.encode())
    h.update(b"\0")
    h.update(url.encode())
    h.update(b"\0")
    if body:
        h.update(body.encode())
    return h.hexdigest()[:40]


class HttpCache:
    def __init__(self, cache_dir: str, offline: bool = False, timeout: float = 25.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.timeout = timeout
        self.live_calls = 0
        self.cache_hits = 0

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, url: str, params: Optional[dict] = None,
            accept: str = "application/json") -> str:
        if params:
            url = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
        return self._fetch("GET", url, None, accept)

    def post(self, url: str, data: dict, accept: str = "application/json") -> str:
        body = urllib.parse.urlencode(data)
        return self._fetch("POST", url, body, accept)

    def _fetch(self, method: str, url: str, body: Optional[str], accept: str) -> str:
        key = _key(method, url, body)
        path = self._path(key)
        if path.exists():
            self.cache_hits += 1
            payload = json.loads(path.read_text(encoding="utf-8"))
            return payload["text"]

        if self.offline:
            raise RuntimeError(
                f"offline mode and no cached response for {method} {url[:120]}"
            )

        host = urllib.parse.urlparse(url).netloc
        _throttle(host)

        headers = {"User-Agent": _UA, "Accept": accept}
        req = urllib.request.Request(
            url, data=body.encode() if body else None, headers=headers, method=method
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            status = resp.status
        self.live_calls += 1

        path.write_text(json.dumps({
            "method": method, "url": url, "status": status, "text": text,
            "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }), encoding="utf-8")
        return text

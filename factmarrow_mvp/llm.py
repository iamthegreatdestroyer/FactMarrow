"""Optional LOCAL-ONLY LLM enrichment via the Ryzanstein gateway (:8000).

Hard constraints (owner's sovereignty + banned-vendor rules):
  * LOCAL MODELS ONLY. The endpoint MUST resolve to a loopback or private address.
    Any public host is refused outright, so this module can never reach a paid API
    (api.openai.com, api.anthropic.com, …). There are no API keys anywhere.
  * The LLM is OPTIONAL. Claim extraction and verdicts are fully determined by the
    deterministic validators + authoritative sources; this only ADDS a readable
    synthesis / extra extracted claims. Any failure (timeout on a saturated gateway,
    connection refused, model substitution) returns ``ok=False`` and the pipeline
    proceeds unchanged.
  * Model-substitution guard: we assert the response echoes back the model we asked
    for (the gateway returns 200 with its default for unknown model names).

Default endpoint http://localhost:8000/v1, model granite4:7b-a1b-h (small/fast).
Override with FACTMARROW_GATEWAY_URL / FACTMARROW_MODEL / FACTMARROW_LLM_TIMEOUT.
"""
from __future__ import annotations

import ipaddress
import json
import os
import socket
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

DEFAULT_BASE = "http://localhost:8000/v1"
DEFAULT_MODEL = "granite4:7b-a1b-h"
DEFAULT_TIMEOUT = 180.0


@dataclass
class LLMResult:
    ok: bool
    text: str = ""
    model: str = ""
    reason: str = ""


def _is_local_or_private(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        ip = socket.gethostbyname(host)
        addr = ipaddress.ip_address(ip)
    except (socket.gaierror, ValueError):
        # cannot resolve -> treat as not-local (refuse)
        return False
    if addr.is_loopback or addr.is_private:
        return True
    # Tailscale CGNAT range 100.64.0.0/10 is private-use for our tailnet.
    return addr in ipaddress.ip_network("100.64.0.0/10")


class LocalLLM:
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 timeout: Optional[float] = None):
        self.base_url = (base_url or os.getenv("FACTMARROW_GATEWAY_URL", DEFAULT_BASE)).rstrip("/")
        self.model = model or os.getenv("FACTMARROW_MODEL", DEFAULT_MODEL)
        self.timeout = float(timeout or os.getenv("FACTMARROW_LLM_TIMEOUT", DEFAULT_TIMEOUT))
        self.last_reason = ""

    def available(self) -> bool:
        host = urllib.parse.urlparse(self.base_url).hostname or ""
        if not _is_local_or_private(host):
            self.last_reason = f"refused: '{host}' is not loopback/private (local-only policy)"
            return False
        return True

    def chat(self, messages: List[dict], max_tokens: int = 512,
             temperature: float = 0.0) -> LLMResult:
        if not self.available():
            return LLMResult(ok=False, reason=self.last_reason)

        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:  # timeout / connection refused / parse error
            return LLMResult(ok=False, reason=f"{type(exc).__name__}: {exc}")

        returned_model = data.get("model", "")
        # Model-substitution guard (gateway returns its default for unknown models).
        base_req = self.model.split(":")[0]
        base_ret = str(returned_model).split(":")[0]
        if returned_model and base_ret and base_ret != base_req:
            return LLMResult(ok=False, model=returned_model,
                             reason=f"model substitution: requested {self.model}, got {returned_model}")
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return LLMResult(ok=False, model=returned_model, reason="no choices in response")
        return LLMResult(ok=True, text=text.strip(), model=returned_model or self.model)

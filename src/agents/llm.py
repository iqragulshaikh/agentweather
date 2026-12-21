"""LLM access with a fallback chain and a complete call log.

Chain: each model in GROQ_MODELS in turn (a retryable failure is retried once), then the
caller falls back to a deterministic template. Every attempt is logged with prompt,
response, latency and status; attempts whose status is not 'ok' form the failure log.
"""
import datetime as dt
import json
import os
import time
import uuid

import requests
from dotenv import load_dotenv

load_dotenv()                      # local runs: read GROQ_API_KEY from .env

URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODELS = "openai/gpt-oss-120b,openai/gpt-oss-20b"     # check yours: list_groq_models.py
RETRYABLE = {429, 500, 502, 503, 504}


def groq_transport(model, messages, timeout, key):
    r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, timeout=timeout,
                      json={"model": model, "messages": messages, "temperature": 0.3, "max_tokens": 1500})
    return r.status_code, r.text


def extract_json(text):
    """The first complete {...} block in text, parsed; None if there is none."""
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except ValueError:
                    break
        start = text.find("{", start + 1)
    return None


class LLM:
    def __init__(self, models=None, key=None, transport=None, timeout=30, sleep=time.sleep,
                 enabled=True, now=None):
        self.models = models or [m.strip() for m in os.getenv("GROQ_MODELS", DEFAULT_MODELS).split(",") if m.strip()]
        self.key = os.getenv("GROQ_API_KEY", "") if key is None else key
        self.transport = transport or groq_transport
        self.timeout, self.sleep, self.enabled = timeout, sleep, enabled
        self.now = now or (lambda: dt.datetime.now(dt.timezone.utc))
        self.calls = []

    def _log(self, agent, model, messages, response, latency, status, error=""):
        self.calls.append(dict(
            call_id=uuid.uuid4().hex, ts=self.now(), agent=agent, provider="groq", model=model,
            prompt="\n".join(m["content"] for m in messages)[:4000], response=response[:4000],
            latency_s=round(latency, 3), status=status, error=error[:500]))

    def ask(self, agent, system, user, parse):
        """parse(text) -> object or None (None = output rejected). Returns the parsed object,
        or None when every model failed (the caller then uses its template)."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if not self.enabled:                                 # --no-llm: a choice, not a failure
            return None
        if not self.key:
            self._log(agent, "-", messages, "", 0.0, "no_api_key", "GROQ_API_KEY is not set; template fallback")
            return None
        for model in self.models:
            for attempt in (1, 2):
                t0, status, err, content, code, parsed = time.time(), "ok", "", "", None, None
                try:
                    code, body = self.transport(model, messages, self.timeout, self.key)
                except requests.Timeout as e:
                    status, err = "timeout", str(e)
                except Exception as e:
                    status, err = "network_error", f"{type(e).__name__}: {e}"
                else:
                    if code != 200:
                        status, err, content = "http_error", f"HTTP {code}", body
                    else:
                        try:
                            content = json.loads(body)["choices"][0]["message"].get("content") or ""
                        except Exception as e:
                            status, err, content = "bad_response", f"{type(e).__name__}: {e}", body
                        else:
                            if not content.strip():
                                status, err = "empty", "empty content"
                            else:
                                parsed = parse(content)
                                if parsed is None:
                                    status, err = "invalid_output", "output did not pass validation"
                self._log(agent, model, messages, content, time.time() - t0, status, err)
                if status == "ok":
                    return parsed
                if attempt == 1 and (status in ("timeout", "network_error") or code in RETRYABLE):
                    self.sleep(2)
                    continue
                break
        return None

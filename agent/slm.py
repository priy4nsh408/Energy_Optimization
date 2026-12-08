"""Local language model client (Ollama), used by the agent team, the chat agent and explanations.

The default model is Mistral 7B (``ollama pull mistral:7b``). Three uses:

* :mod:`agent.team` - the Detector, Planner and Executor agents answer in JSON
  that matches a schema (Ollama "structured outputs"), so their decisions can
  be checked before anything happens;
* :mod:`services.chat` - the dashboard chat agent writes answers from live facts;
* :mod:`agent.explainer` - plain-language explanations of actions waiting for approval.

The model never bypasses the deterministic safety validator, and every caller
has a rule-based or template fallback, so the system also works without
Ollama. After a connection failure the client stops trying for
``RETRY_AFTER_S`` seconds, so a missing Ollama does not slow every request.

    ollama pull mistral:7b            # once
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any

import requests

from config import SLMSettings

logger = logging.getLogger(__name__)
_THINK = re.compile(r"<think>.*?</think>", re.S)      # some models print their reasoning first
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)
RETRY_AFTER_S = 60.0


class SLMError(RuntimeError):
    """The model did not produce a usable answer (not running, model missing, timeout, invalid reply)."""


class OllamaSLM:
    def __init__(self, settings: SLMSettings, session: requests.Session | None = None) -> None:
        self.settings = settings
        self.session = session or requests.Session()
        self._down_until = 0.0
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return f"{self.settings.model} (Ollama)"

    @property
    def model(self) -> str:
        return self.settings.model

    # -- requests ---------------------------------------------------------------------
    def chat(self, messages: list[dict[str, str]], *, max_tokens: int = 300, temperature: float = 0.2,
             schema: dict[str, Any] | None = None) -> str:
        """One assistant message for a chat history; raises :class:`SLMError`."""
        with self._lock:
            wait = self._down_until - time.monotonic()
        if wait > 0:
            raise SLMError(f"{self.name}: not reachable, retrying in {wait:.0f} s")
        body: dict[str, Any] = {"model": self.settings.model, "stream": False, "messages": messages,
                                "options": {"temperature": temperature, "num_predict": max_tokens}}
        if schema is not None:
            body["format"] = schema
        try:
            response = self.session.post(f"{self.settings.base_url}/api/chat", json=body,
                                         timeout=self.settings.timeout_s)
            if response.status_code == 400 and schema is not None:
                # Ollama before 0.5 has no JSON-schema outputs: ask for plain JSON instead.
                response = self.session.post(f"{self.settings.base_url}/api/chat", json={**body, "format": "json"},
                                             timeout=self.settings.timeout_s)
            if response.status_code == 404:
                detail = ""
                try:
                    detail = str(response.json().get("error", ""))
                except ValueError:
                    pass
                raise SLMError(f"{self.name}: Ollama has no model '{self.settings.model}' ({detail or 'not found'}). "
                               f"Run: ollama pull {self.settings.model}  (ollama list shows the models you have)")
            response.raise_for_status()
            text = str(response.json()["message"]["content"])
        except requests.ConnectionError as exc:
            with self._lock:
                self._down_until = time.monotonic() + RETRY_AFTER_S
            raise SLMError(f"{self.name}: Ollama not reachable at {self.settings.base_url}") from exc
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            raise SLMError(f"{self.name}: {exc}") from exc
        text = _THINK.sub("", text).strip()
        if not text:
            raise SLMError(f"{self.name}: empty answer")
        return text

    def generate(self, system: str, prompt: str, *, max_tokens: int = 300) -> str:
        """One plain-text answer to ``prompt``; raises :class:`SLMError`."""
        return self.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                         max_tokens=max_tokens)

    def generate_json(self, system: str, prompt: str, schema: dict[str, Any], *,
                      max_tokens: int = 700) -> dict[str, Any]:
        """A JSON object matching ``schema`` (one retry on an invalid answer); raises :class:`SLMError`."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        last = ""
        for attempt in range(2):
            text = self.chat(messages, max_tokens=max_tokens, temperature=0.1, schema=schema)
            last = text
            try:
                value = json.loads(_FENCE.sub("", text.strip()))
            except ValueError:
                value = None
            if isinstance(value, dict) and all(k in value for k in schema.get("required", [])):
                return value
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "That was not a JSON object with all required fields "
                                                     f"{schema.get('required', [])}. Answer again with JSON only."}]
            logger.info("Model answer was not valid JSON; asking again", extra={"attempt": attempt + 1})
        raise SLMError(f"{self.name}: no valid JSON after 2 attempts ({last[:120]!r})")

    def available(self) -> tuple[bool, str]:
        """Whether Ollama answers and has the model (for preflight)."""
        try:
            response = self.session.get(f"{self.settings.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            names = {m.get("name", "") for m in response.json().get("models", [])}
        except (requests.RequestException, ValueError) as exc:
            return False, f"Ollama not reachable at {self.settings.base_url} ({exc.__class__.__name__})"
        wanted = self.settings.model
        if wanted in names or f"{wanted}:latest" in names:
            return True, f"{wanted} served by Ollama at {self.settings.base_url}"
        return False, f"model {wanted} not pulled (Ollama has: {', '.join(sorted(names)) or 'none'})"


def create_slm(settings: SLMSettings) -> OllamaSLM | None:
    """The configured model client, or ``None`` (``SLM_PROVIDER=off``: templates only)."""
    return OllamaSLM(settings) if settings.enabled else None

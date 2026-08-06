"""Single LLM entry point for the seed-time tooling (extract / triage / benchmark).

Backend is chosen by the SHAPE of the model name, matching the convention
query.py already uses at runtime:

    "anthropic/claude-sonnet-4.5"   contains "/"  -> OpenRouter
    "kimi-k2.6"                     no "/"        -> Ollama Cloud, else local Ollama

That keeps `--model` the only thing a caller has to change to switch provider.

WHY THIS IS SHARED
------------------
extract_edges, triage_edges and scenario_benchmark each need the same three
behaviours, and getting any of them wrong is expensive rather than merely broken:

  1. Auth/billing/quota failures must ABORT, not degrade. A swallowed HTTP 402 once
     turned a whole extraction run into twenty "!" marks and an empty queue at exit 0,
     which reads as "this Act establishes no rules" rather than "the account is out of
     credits". False negatives with no visible failure are the worst outcome on a paid
     pipeline.
  2. Transport bugs must not be mistaken for model incapability. An earlier round of
     this project concluded entailment "needs a bigger model"; it was an Ollama
     transport bug. Same class of error, wrong conclusion drawn, weeks of direction.
  3. Reasoning models return their scratchpad in a separate field. It must never be
     concatenated into the answer, or JSON parsing downstream sees prose first.
"""
from __future__ import annotations

import os
from typing import Optional

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OLLAMA_CLOUD_URL = "https://ollama.com/api/chat"
OLLAMA_LOCAL_URL = "http://localhost:11434/api/chat"

# Statuses where every subsequent call fails identically, so retrying or continuing
# only buries the cause.
FATAL_STATUSES = (401, 402, 403, 429)


class FatalAPIError(RuntimeError):
    """Auth, billing or quota failure. Callers must stop, not skip and continue."""


def uses_openrouter(model: str) -> bool:
    return "/" in model


def _fatal(status: int, body_json, body_text: str) -> FatalAPIError:
    detail = ""
    try:
        err = body_json.get("error")
        detail = err.get("message", "") if isinstance(err, dict) else str(err or "")
    except Exception:
        pass
    return FatalAPIError(f"HTTP {status}: {detail or body_text[:200]}")


def call_llm(prompt: str, model: str, *, api_key: str = "", max_tokens: int = 1500,
             temperature: float = 0.0, timeout: int = 180,
             force_json: bool = False, think: bool = False) -> Optional[str]:
    """Return the assistant's text, or None for a recoverable failure.

    Raises FatalAPIError on auth/billing/quota so the caller can abort the batch.
    """
    if uses_openrouter(model):
        key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                   "X-Title": "CGLA-Legal"}
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "temperature": temperature, "max_tokens": max_tokens}
        url = OPENROUTER_URL
    else:
        key = api_key or os.environ.get("OLLAMA_API_KEY", "")
        url = OLLAMA_CLOUD_URL if key else OLLAMA_LOCAL_URL
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "stream": False,
                   # num_predict caps reasoning AND answer together. On a reasoning
                   # model that makes thinking actively dangerous here: kimi-k2.6 spent
                   # all 1500 tokens thinking and returned EMPTY content, then spent
                   # 34,761 at num_predict=8000 and still returned empty. Same prompt
                   # with think=False: 13s, 2.7KB of content, 6 rules parsed. Structured
                   # extraction wants the answer, not the deliberation.
                   "think": think,
                   "options": {"temperature": temperature, "num_predict": max_tokens}}
        if force_json:
            payload["format"] = "json"

    try:
        r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except Exception:
        return None

    if r.status_code in FATAL_STATUSES:
        try:
            raise _fatal(r.status_code, r.json(), r.text)
        except FatalAPIError:
            raise
        except Exception:
            raise _fatal(r.status_code, {}, r.text)
    if not r.ok:
        return None

    try:
        data = r.json()
    except Exception:
        return None

    if uses_openrouter(model):
        try:
            return (data["choices"][0]["message"]["content"] or "").strip()
        except Exception:
            return None

    msg = data.get("message") or {}
    # Deliberately ignore msg["thinking"]. Reasoning models return their scratchpad
    # there; folding it into the answer puts prose ahead of the JSON the callers parse.
    content = (msg.get("content") or data.get("response") or "").strip()
    return content or None

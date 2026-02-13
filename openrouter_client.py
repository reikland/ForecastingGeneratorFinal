from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Dict, List

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

MODEL_DRAFT = "openai/gpt-5.2-chat"
MODEL_ONLINE = "openai/gpt-5.2-chat:online"
MODEL_DEDUPE = "openai/gpt-5.2-chat"


@dataclass
class ORConfig:
    api_key: str
    model: str
    temperature: float = 0.2
    max_tokens: int = 1600
    timeout_s: int = 120
    retries: int = 2
    backoff_s: float = 1.2
    referer: str = "http://localhost:8501"
    title: str = "Topic2ForecastQ Streamlit"


def clamp_temp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def make_cfg(
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    referer: str,
    title: str,
    timeout_s: int = 120,
    retries: int = 2,
    backoff_s: float = 1.2,
) -> ORConfig:
    return ORConfig(
        api_key=api_key,
        model=model,
        temperature=clamp_temp(temperature),
        max_tokens=int(max_tokens),
        timeout_s=int(timeout_s),
        retries=int(retries),
        backoff_s=float(backoff_s),
        referer=referer,
        title=title,
    )


def _parse_error_message(response: requests.Response) -> str:
    try:
        body = response.json()
        return body.get("error", {}).get("message") or body.get("message") or response.text
    except Exception:
        return response.text


def openrouter_chat(cfg: ORConfig, messages: List[Dict[str, str]]) -> str:
    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": cfg.referer,
        "X-Title": cfg.title,
    }
    payload = {
        "model": cfg.model,
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
    }

    for attempt in range(cfg.retries + 1):
        try:
            response = requests.post(OPENROUTER_URL, headers=headers, data=json.dumps(payload), timeout=cfg.timeout_s)
            if response.status_code >= 400:
                raise RuntimeError(f"OpenRouter HTTP {response.status_code}: {_parse_error_message(response)}")
            data = response.json()
            return (data["choices"][0]["message"]["content"] or "").strip()
        except Exception:
            if attempt < cfg.retries:
                time.sleep(cfg.backoff_s * (2**attempt))
            else:
                raise
    raise RuntimeError("OpenRouter call failed after retries.")


def run_or(cfg: ORConfig, system: str, user: str) -> str:
    return openrouter_chat(cfg, [{"role": "system", "content": system}, {"role": "user", "content": user}])


def run_plain_user(cfg: ORConfig, user: str) -> str:
    return openrouter_chat(cfg, [{"role": "user", "content": user}])


def make_draft_cfg(api_key: str, temperature: float, max_tokens: int, referer: str, title: str) -> ORConfig:
    return make_cfg(api_key, MODEL_DRAFT, temperature, max(600, int(max_tokens)), referer, title)


def make_online_cfg(api_key: str, temperature: float, max_tokens: int, referer: str, title: str) -> ORConfig:
    return make_cfg(api_key, MODEL_ONLINE, temperature, max_tokens, referer, title)


def make_dedupe_cfg(api_key: str, referer: str, title: str, max_tokens: int = 900) -> ORConfig:
    return make_cfg(api_key, MODEL_DEDUPE, 0.0, max_tokens, referer, title)

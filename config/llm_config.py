from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional


class LLMConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class ProviderConfig:
    provider: str  # "openai" | "ollama"
    model: str
    temperature: float = 0.7
    base_url: Optional[str] = None
    api_key: Optional[str] = None


def _env(name: str) -> Optional[str]:
    val = os.getenv(name)
    return val if val and val.strip() else None


def build_llm_config(cfg: ProviderConfig) -> Dict[str, Any]:
    """
    Build an AutoGen-compatible llm_config dict.

    Notes:
    - AutoGen uses `config_list` entries for OpenAI-like providers.
    - Ollama can be used via its OpenAI-compatible API:
      base_url: http://localhost:11434/v1
      api_key: any non-empty string (Ollama ignores it, but some clients require it)
    """
    provider = (cfg.provider or "").strip().lower()
    if provider not in {"openai", "ollama"}:
        raise LLMConfigError(f"Unsupported provider: {cfg.provider!r}. Use 'openai' or 'ollama'.")

    if not cfg.model or not cfg.model.strip():
        raise LLMConfigError("Model must be non-empty.")

    temperature = float(cfg.temperature)
    if not (0.0 <= temperature <= 2.0):
        raise LLMConfigError("temperature must be in [0.0, 2.0].")

    if provider == "openai":
        api_key = cfg.api_key or _env("OPENAI_API_KEY")
        if not api_key:
            raise LLMConfigError(
                "OPENAI_API_KEY is not set. Export it or switch provider to ollama."
            )
        return {
            "temperature": temperature,
            "config_list": [{"model": cfg.model, "api_key": api_key}],
        }

    # provider == "ollama"
    base_url = cfg.base_url or _env("OLLAMA_BASE_URL") or "http://localhost:11434/v1"
    api_key = cfg.api_key or _env("OLLAMA_API_KEY") or "ollama"
    return {
        "temperature": temperature,
        "config_list": [{"model": cfg.model, "api_key": api_key, "base_url": base_url}],
    }


def load_agent_provider_configs_from_env(prefix: str = "AGENT_") -> Dict[str, ProviderConfig]:
    """
    Optional advanced config (ER-03):

    Define per-agent JSON via env var:
      AGENT_OPTIMIST='{\"provider\":\"openai\",\"model\":\"gpt-4o-mini\",\"temperature\":0.9}'
      AGENT_SKEPTIC='{\"provider\":\"ollama\",\"model\":\"llama3\",\"temperature\":0.7,\"base_url\":\"http://localhost:11434/v1\"}'
      AGENT_ANALYST='{\"provider\":\"openai\",\"model\":\"gpt-4o-mini\",\"temperature\":0.3}'
      AGENT_MODERATOR='{\"provider\":\"openai\",\"model\":\"gpt-4o-mini\",\"temperature\":0.2}'

    Returns mapping keys: optimist/skeptic/analyst/moderator (lowercase).
    Missing env vars are simply omitted.
    """
    out: Dict[str, ProviderConfig] = {}
    for key in ["OPTIMIST", "SKEPTIC", "ANALYST", "MODERATOR"]:
        raw = _env(f"{prefix}{key}")
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except Exception as e:
            raise LLMConfigError(f"Invalid JSON in {prefix}{key}: {e}") from e
        try:
            out[key.lower()] = ProviderConfig(
                provider=str(data.get("provider", "")).strip(),
                model=str(data.get("model", "")).strip(),
                temperature=float(data.get("temperature", 0.7)),
                base_url=data.get("base_url"),
                api_key=data.get("api_key"),
            )
        except Exception as e:
            raise LLMConfigError(f"Invalid fields in {prefix}{key}: {e}") from e
    return out


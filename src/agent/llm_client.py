import json
import logging
import os
import re
from typing import Any, Dict, Optional
import requests

logger = logging.getLogger(__name__)


def load_dotenv_file(dotenv_path: str = ".env") -> None:
    """
    Lightweight .env loader (no external dependency required).
    Loads KEY=VALUE pairs into os.environ without overwriting existing variables.
    """
    if not os.path.exists(dotenv_path):
        return
    try:
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                key, val = stripped.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and val and key not in os.environ:
                    os.environ[key] = val
    except Exception as e:
        logger.warning(f"Could not read {dotenv_path}: {e}")


class LLMClient:
    """
    Unified REST client for real LLM API integration across:
    - Google Gemini (`GEMINI_API_KEY` / `GOOGLE_API_KEY`)
    - OpenAI & OpenAI-compatible endpoints (`OPENAI_API_KEY`, `OPENAI_BASE_URL`)
    - Anthropic Claude (`ANTHROPIC_API_KEY`)
    """

    DEFAULT_MODELS = {
        "gemini": "gemini-3.8-flash",
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-5-sonnet-latest",
    }

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 25,
        temperature: float = 0.1,
        dotenv_path: str = ".env",
    ):
        load_dotenv_file(dotenv_path)
        self.timeout = timeout
        self.temperature = temperature

        env_provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
        chosen = (provider or env_provider).lower() if (provider or env_provider) else ""

        gemini_key = (api_key if chosen == "gemini" else None) or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        openai_key = (api_key if chosen == "openai" else None) or os.environ.get("OPENAI_API_KEY")
        anthropic_key = (api_key if chosen == "anthropic" else None) or os.environ.get("ANTHROPIC_API_KEY")

        if chosen == "gemini" or (not chosen and gemini_key):
            self.provider = "gemini"
            self.api_key = gemini_key
            self.base_url = base_url or "https://generativelanguage.googleapis.com/v1beta"
        elif chosen == "openai" or (not chosen and openai_key):
            self.provider = "openai"
            self.api_key = openai_key
            self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        elif chosen == "anthropic" or (not chosen and anthropic_key):
            self.provider = "anthropic"
            self.api_key = anthropic_key
            self.base_url = (base_url or "https://api.anthropic.com/v1").rstrip("/")
        else:
            self.provider = "none"
            self.api_key = None
            self.base_url = ""

        env_model = os.environ.get("LLM_MODEL", "").strip()
        self.model = model or env_model or self.DEFAULT_MODELS.get(self.provider, "")

    @property
    def is_configured(self) -> bool:
        return self.provider != "none" and bool(self.api_key)

    @staticmethod
    def extract_json_object(raw_text: str) -> Dict[str, Any]:
        """
        Extracts and parses a JSON object from LLM text, stripping optional
        markdown code fences.
        """
        cleaned = raw_text.strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1)
        elif not cleaned.startswith("{"):
            brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if brace_match:
                cleaned = brace_match.group(0)

        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("LLM response JSON must be a dictionary object.")
        return parsed

    def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """
        Dispatches a structured JSON completion request to the active LLM provider.
        """
        if not self.is_configured:
            raise RuntimeError(
                "No LLM API key configured. Set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY."
            )

        if self.provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt)
        if self.provider == "openai":
            return self._call_openai(system_prompt, user_prompt)
        if self.provider == "anthropic":
            return self._call_anthropic(system_prompt, user_prompt)

        raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        url = f"{self.base_url}/models/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "responseMimeType": "application/json",
            },
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        body = resp.json()

        candidates = body.get("candidates", [])
        if not candidates:
            raise ValueError(f"Gemini returned empty candidates: {body}")

        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        return self.extract_json_object(text)

    def _call_openai(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        body = resp.json()

        choices = body.get("choices", [])
        if not choices:
            raise ValueError(f"OpenAI returned empty choices: {body}")

        text = choices[0].get("message", {}).get("content", "")
        return self.extract_json_object(text)

    def _call_anthropic(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        url = f"{self.base_url}/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": self.model,
            "max_tokens": 1024,
            "temperature": self.temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        body = resp.json()

        content_blocks = body.get("content", [])
        text = "".join(b.get("text", "") for b in content_blocks if b.get("type") == "text")
        return self.extract_json_object(text)

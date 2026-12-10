"""
Quick connectivity and latency test for the configured Gemini/LLM API key in .env.
"""
import os
import time
import requests
from src.agent.llm_client import LLMClient, load_dotenv_file


def main():
    load_dotenv_file(".env")
    client = LLMClient()
    print(f"Provider: {client.provider} | Model: {client.model} | Configured: {client.is_configured}")
    if not client.is_configured:
        print("No API key found in .env or environment.")
        return

    if client.provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        candidates = [client.model, "gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-flash-lite-latest"]
        seen = set()
        for model in candidates:
            if model in seen:
                continue
            seen.add(model)
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            t0 = time.perf_counter()
            try:
                r = requests.post(
                    url,
                    headers={"Content-Type": "application/json", "x-goog-api-key": key},
                    json={
                        "contents": [{"role": "user", "parts": [{"text": 'Return JSON {"status": "ok"}'}]}],
                        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
                    },
                    timeout=20,
                )
                dt = time.perf_counter() - t0
                print(f"  - {model} ({dt:.2f}s) -> HTTP {r.status_code}: {r.text[:220]}")
            except Exception as exc:
                dt = time.perf_counter() - t0
                print(f"  - {model} ({dt:.2f}s) -> ERROR: {exc}")
    else:
        res = client.generate_json(
            'Return a JSON object: {"status": "ok", "message": "connected"}',
            "Confirm API connection.",
        )
        print("SUCCESS:", res)


if __name__ == "__main__":
    main()

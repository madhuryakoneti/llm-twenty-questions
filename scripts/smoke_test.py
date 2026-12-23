"""Step 1 smoke test: can we reach every model in config/models.toml?

For each model it asks one yes/no question and prints the answer and latency.
For Groq it also lists the model ids your key can use and shows your rate limits
(read from the x-ratelimit-* response headers).

Run from the repo root:  python scripts/smoke_test.py
"""
from __future__ import annotations

import os
import sys
import time
import tomllib
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
GROQ_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
GROQ_KEY = os.environ.get("GROQ_API_KEY", "")

SYSTEM = "You are playing Twenty Questions. The secret object is: a banana. Answer only 'yes' or 'no'."
QUESTION = "Is it a fruit?"


def ask_ollama(model: str, extra: dict) -> tuple[str, dict]:
    r = requests.post(f"{OLLAMA_HOST}/api/chat", timeout=300, json={
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": QUESTION}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 10},
        **extra,
    })
    r.raise_for_status()
    return r.json()["message"]["content"], {}


def groq_headers() -> dict:
    return {"Authorization": f"Bearer {GROQ_KEY}"}


def ask_groq(model: str, extra: dict) -> tuple[str, dict]:
    r = requests.post(f"{GROQ_URL}/chat/completions", headers=groq_headers(), timeout=60, json={
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": QUESTION}],
        "temperature": 0,
        # Reasoning models (e.g. gpt-oss) spend tokens "thinking" before they answer, so allow room.
        "max_tokens": 1024,
        **extra,
    })
    r.raise_for_status()
    limits = {k: v for k, v in r.headers.items() if k.lower().startswith("x-ratelimit")}
    body = r.json()
    usage = body.get("usage", {})
    limits["(tokens used: prompt / completion)"] = f"{usage.get('prompt_tokens')} / {usage.get('completion_tokens')}"
    return body["choices"][0]["message"]["content"] or "", limits


def list_groq_models() -> list[str]:
    r = requests.get(f"{GROQ_URL}/models", headers=groq_headers(), timeout=30)
    r.raise_for_status()
    return sorted(m["id"] for m in r.json().get("data", []))


def list_ollama_models() -> list[str]:
    r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=10)
    r.raise_for_status()
    return sorted(m["name"] for m in r.json().get("models", []))


def main() -> int:
    config = tomllib.loads((ROOT / "config" / "models.toml").read_text())["models"]
    providers = {m["provider"] for m in config.values()}
    failures = 0

    if "ollama" in providers:
        try:
            print(f"[OK] Ollama reachable at {OLLAMA_HOST}; pulled models: {', '.join(list_ollama_models()) or '(none)'}")
        except requests.RequestException as exc:
            print(f"[FAIL] Ollama not reachable at {OLLAMA_HOST}: {exc}\n       Is the Ollama app running?")
            failures += 1

    if "groq" in providers or GROQ_KEY:
        if not GROQ_KEY:
            print("[FAIL] GROQ_API_KEY is not set in .env")
            failures += 1
        else:
            try:
                ids = list_groq_models()
                print(f"[OK] Groq key works; {len(ids)} models available:")
                for i in ids:
                    print(f"       {i}")
            except requests.RequestException as exc:
                print(f"[FAIL] Groq: {exc}")
                failures += 1

    print(f'\nAsking every configured model: "{QUESTION}" (secret: banana, expected: yes)\n')
    for name, m in config.items():
        t0 = time.perf_counter()
        try:
            ask = ask_ollama if m["provider"] == "ollama" else ask_groq
            answer, limits = ask(m["model"], m.get("extra", {}))
        except (requests.RequestException, KeyError) as exc:
            print(f"[FAIL] {name:<16} ({m['provider']}:{m['model']}): {exc}")
            failures += 1
            continue
        secs = time.perf_counter() - t0
        print(f"[OK]   {name:<16} {secs:5.1f}s  answer: {answer.strip()!r}")
        for k, v in sorted(limits.items()):
            print(f"         {k}: {v}")

    print("\nAll good - Step 1 complete." if not failures else f"\n{failures} problem(s) above.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

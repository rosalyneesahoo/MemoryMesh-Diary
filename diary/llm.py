"""The language model: Google Gemini (free API key) or a local Ollama model (fully private). Standard library only."""
import json
import os
import re
import time
import urllib.error
import urllib.request


class LLMError(Exception):
    pass


def _post(url, body, headers, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def provider():
    if os.getenv("OLLAMA_MODEL"):
        return "ollama:" + os.getenv("OLLAMA_MODEL")
    if os.getenv("GEMINI_API_KEY"):
        return "gemini:" + os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    return None


def _gemini(prompt, as_json):
    models = [os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"), "gemini-3.1-flash-lite", "gemini-3.8-flash"]
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if as_json:
        body["generationConfig"] = {"responseMimeType": "application/json"}
    last = "no response"
    for model in dict.fromkeys(models):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for attempt in range(2):
            try:
                data = _post(url, body, {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, 60)
                parts = data["candidates"][0]["content"]["parts"]
                return "".join(p.get("text", "") for p in parts if not p.get("thought"))
            except urllib.error.HTTPError as e:
                last = f"{model}: HTTP {e.code} {e.read().decode(errors='ignore')[:200]}"
                if e.code in (400, 401, 403):
                    raise LLMError("Gemini rejected the request. Check GEMINI_API_KEY. " + last)
                if e.code in (429, 500, 503) and attempt == 0:
                    time.sleep(3)
                    continue
                break                      # e.g. 404: try the next model
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as e:
                last = f"{model}: {e!r}"
                break
    raise LLMError(last)


def _ollama(prompt, as_json):
    body = {"model": os.environ["OLLAMA_MODEL"], "prompt": prompt, "stream": False}
    if as_json:
        body["format"] = "json"
    try:
        return _post(os.getenv("OLLAMA_URL", "http://127.0.0.1:11434") + "/api/generate", body, {}, 300)["response"]
    except Exception as e:  # noqa: BLE001
        raise LLMError(f"Ollama not reachable: {e}")


def generate(prompt, as_json=False):
    if not provider():
        raise LLMError("No AI configured. Add GEMINI_API_KEY (or OLLAMA_MODEL) to the .env file and restart.")
    text = (_ollama if os.getenv("OLLAMA_MODEL") else _gemini)(prompt, as_json)
    if not as_json:
        return text.strip()
    try:
        return json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()))
    except ValueError:
        raise LLMError("The AI did not return valid JSON. Press 'Analyse again'.")

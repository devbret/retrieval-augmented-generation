import json
import threading
import time
from typing import List

import requests

from rag_server.config import (
    LLM_BACKEND,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
)


def call_openai_like(messages: List[dict], max_tokens: int, temperature: float) -> str:
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"} if OPENAI_API_KEY else {}
    payload = {
        "model": OPENAI_MODEL,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    if max_tokens > 0:
        payload["max_tokens"] = max_tokens
    r = requests.post(f"{OPENAI_BASE_URL}/chat/completions", headers=headers, json=payload, timeout=300)
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"]


def _ollama_options(max_tokens: int, temperature: float) -> dict:
    num_predict = max_tokens if max_tokens > 0 else -1
    return {"temperature": temperature, "num_predict": num_predict, "num_ctx": OLLAMA_NUM_CTX}


def call_ollama(messages: List[dict], max_tokens: int, temperature: float) -> str:
    chat_payload = {
        "model": OLLAMA_MODEL,
        "options": _ollama_options(max_tokens, temperature),
        "messages": messages,
        "think": False,
        "stream": False,
    }

    chat_url = f"{OLLAMA_BASE_URL}/api/chat"
    r = requests.post(chat_url, json=chat_payload, timeout=300)

    if r.status_code == 400 and "think" in r.text.lower():
        chat_payload.pop("think", None)
        r = requests.post(chat_url, json=chat_payload, timeout=300)

    if r.status_code == 404:
        gen_url = f"{OLLAMA_BASE_URL}/api/generate"
        gen_payload = {
            "model": OLLAMA_MODEL,
            "prompt": "\n\n".join(m["content"] for m in messages),
            "options": _ollama_options(max_tokens, temperature),
            "stream": False,
        }
        r = requests.post(gen_url, json=gen_payload, timeout=300)
        r.raise_for_status()
        data = r.json()
        if "response" in data:
            return data["response"]
        return json.dumps(data)

    r.raise_for_status()
    data = r.json()

    if "message" in data and "content" in data["message"]:
        content = data["message"]["content"]
        if not content and data["message"].get("thinking"):
            content = data["message"]["thinking"]
        return content
    if "choices" in data:
        return data["choices"][0]["message"]["content"]

    return json.dumps(data)


def stream_ollama(messages: List[dict], max_tokens: int, temperature: float, think: bool = False):
    chat_payload = {
        "model": OLLAMA_MODEL,
        "options": _ollama_options(max_tokens, temperature),
        "messages": messages,
        "think": think,
        "stream": True,
    }
    chat_url = f"{OLLAMA_BASE_URL}/api/chat"
    r = requests.post(chat_url, json=chat_payload, stream=True, timeout=300)

    if r.status_code == 400 and "think" in r.text.lower():
        chat_payload.pop("think", None)
        r = requests.post(chat_url, json=chat_payload, stream=True, timeout=300)

    if r.status_code == 404:
        yield "token", call_ollama(messages, max_tokens, temperature)
        return

    r.raise_for_status()
    for line in r.iter_lines():
        if not line:
            continue
        data = json.loads(line)
        msg = data.get("message", {})
        if msg.get("thinking"):
            yield "thinking", msg["thinking"]
        if msg.get("content"):
            yield "token", msg["content"]
        if data.get("done"):
            break


def llm_answer(messages: List[dict], max_tokens: int, temperature: float) -> str:
    if LLM_BACKEND == "ollama":
        return call_ollama(messages, max_tokens, temperature)
    return call_openai_like(messages, max_tokens, temperature)


_llm_status_cache = {"checked": 0.0, "status": {"reachable": None, "model_available": None}}
_llm_status_lock = threading.Lock()


def check_llm() -> dict:
    if LLM_BACKEND != "ollama":
        return {"reachable": None, "model_available": None}
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
        available = OLLAMA_MODEL in names or any(
            n.split(":")[0] == OLLAMA_MODEL for n in names
        )
        return {"reachable": True, "model_available": available}
    except Exception:
        return {"reachable": False, "model_available": False}


def llm_status(max_age: float = 60.0) -> dict:
    with _llm_status_lock:
        if time.time() - _llm_status_cache["checked"] > max_age:
            _llm_status_cache["status"] = check_llm()
            _llm_status_cache["checked"] = time.time()
        return _llm_status_cache["status"]


_startup_status = llm_status(max_age=0)
if _startup_status["reachable"] is False:
    print(f"[llm] WARNING: cannot reach Ollama at {OLLAMA_BASE_URL}")
elif _startup_status["model_available"] is False:
    print(f"[llm] WARNING: model '{OLLAMA_MODEL}' not found on Ollama at {OLLAMA_BASE_URL}")
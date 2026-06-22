# utils/llm.py
#
# SINGLE RESPONSIBILITY: Talk to the LLM. That's it.
# This file knows nothing about vectors, chunks, or RAG strategies.
# Input: text. Output: text.
#
# We talk to Ollama via its REST API on localhost:11434
# No LangChain. No SDKs. Just HTTP — so you see exactly what's happening.

import requests
import json

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "llama3.2:3b"


def call_llm(prompt: str,
             model: str = DEFAULT_MODEL,
             system: str = None,
             temperature: float = 0.7) -> str:
    """
    Send a single prompt, get a single response. Stateless.

    This is the function 90% of RAG types will use.
    The RAG logic builds the prompt string (with retrieved context baked in),
    passes it here, and gets back the answer.

    Args:
        prompt:      The user's message or the full RAG prompt
        model:       Which Ollama model to use
        system:      System prompt — sets the LLM's persona or rules
                     e.g. "You are a factual assistant. Only use provided context."
        temperature: 0.0 = deterministic, 1.0 = creative. 
                     For RAG we usually want low (0.1-0.3) for factual accuracy.

    Returns:
        The model's response as a plain string.
    """
    messages = []

    if system:
        messages.append({"role": "system", "content": system})

    messages.append({"role": "user", "content": prompt})

    return _post(messages, model, temperature)


def call_llm_with_history(messages: list[dict],
                           model: str = DEFAULT_MODEL,
                           temperature: float = 0.7) -> str:
    """
    Send a full conversation history and get the next response.

    Used by: Conversational RAG, Agentic RAG, Self-RAG
    
    'messages' is a list of dicts with 'role' and 'content':
        [
            {"role": "system",    "content": "You are a helpful assistant."},
            {"role": "user",      "content": "What is machine learning?"},
            {"role": "assistant", "content": "Machine learning is..."},
            {"role": "user",      "content": "Give me an example."},  ← latest
        ]

    Ollama uses the full history to generate a context-aware reply.
    This is how ChatGPT "remembers" earlier parts of a conversation.
    """
    return _post(messages, model, temperature)


def call_llm_json(prompt: str,
                  model: str = DEFAULT_MODEL,
                  system: str = None) -> dict | None:
    """
    Ask the LLM to respond ONLY in JSON. Parse and return the dict.

    Used by: Self-RAG (for grading), Adaptive RAG (for routing decisions),
             Corrective RAG (for relevance scoring)

    The system prompt is critical here — without it, models often add
    markdown fences (```json) or explanation text, which breaks JSON parsing.
    We strip those defensively anyway.
    """
    json_system = (
        "You must respond with valid JSON only. "
        "No explanation, no markdown, no code fences. "
        "Just the raw JSON object."
    )
    if system:
        json_system = system + "\n" + json_system

    raw = call_llm(prompt, model=model, system=json_system, temperature=0.0)
    # temperature=0.0 → deterministic, reduces chance of malformed JSON

    return _parse_json_safe(raw)


def _post(messages: list[dict], model: str, temperature: float) -> str:
    """
    Internal function. Makes the actual HTTP POST to Ollama.
    Prefixed with _ by convention: don't call this directly from outside.
    """
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature
        }
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()  # Raises exception if status is 4xx/5xx
        return response.json()["message"]["content"]

    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Cannot connect to Ollama. Is it running?\n"
            "Start it with: ollama serve"
        )
    except requests.exceptions.Timeout:
        raise RuntimeError(
            "Ollama timed out after 120 seconds. "
            "The model may be overloaded or the prompt too long."
        )
    except KeyError:
        raise RuntimeError(
            f"Unexpected Ollama response format: {response.json()}"
        )


def _parse_json_safe(text: str) -> dict | None:
    """
    Try to parse JSON from LLM output even if it's slightly messy.
    Models sometimes wrap JSON in ```json ... ``` despite instructions.
    """
    # Strip markdown code fences if present
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first line (```json or ```) and last line (```)
        text = "\n".join(lines[1:-1])

    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        print(f"[llm.py] JSON parse failed: {e}\nRaw output: {text[:200]}")
        return None


def list_models() -> list[str]:
    """
    Ask Ollama which models are locally available.
    Useful for debugging / letting users pick a model.
    """
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=10)
        response.raise_for_status()
        return [m["name"] for m in response.json().get("models", [])]
    except Exception as e:
        return [f"Error fetching models: {e}"]
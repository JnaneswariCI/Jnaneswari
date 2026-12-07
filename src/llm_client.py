"""Provide an OpenRouter-shaped interface with offline execution by default."""
import os
import time
import warnings

import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
MODEL = "openai/gpt-4o-mini"
recovered_rate_limits = 0


def reset():
    """Reset the mock transport and the recovered rate-limit counter."""
    global recovered_rate_limits
    recovered_rate_limits = 0
    mock_llm.reset()


def _request(post, url, headers, payload):
    """Return the first successful response or raise with its HTTP status."""
    global recovered_rate_limits
    for attempt in range(MAX_RETRIES + 1):
        response = post(url, headers=headers, json=payload, timeout=30)
        if response.status_code == 200:
            recovered_rate_limits += attempt
            return response.json()
        if response.status_code != 429 or attempt == MAX_RETRIES:
            details = response.text
            raise RuntimeError(f"Chat endpoint HTTP {response.status_code}: {details}")
        time.sleep(BASE_DELAY * (2 ** attempt))


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Return the chat completion text and warn when the response is truncated."""
    if os.getenv("LLM_MODE") == "live":
        import requests

        post = requests.post
        key = os.environ["OPENROUTER_API_KEY"]
    else:
        post, key = mock_llm.post, "offline-mock"
    response = _request(
        post, mock_llm.URL, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens},
    )
    choice = response["choices"][0]
    if choice["finish_reason"] == "length":
        warnings.warn('Chat response truncated (finish_reason="length").', stacklevel=2)
    return choice["message"]["content"]


def demonstrations():
    """Exercise status handling, truncation, message history and rate-limit recovery."""
    question = {"role": "user", "content": "What is my name?"}
    payload = {"model": MODEL, "messages": [question]}
    headers = {"Authorization": "Bearer offline-mock", "Content-Type": "application/json"}
    reset()
    unauthorized = mock_llm.post(mock_llm.URL, json=payload).status_code
    reset()
    missing = mock_llm.post(f"{mock_llm.URL}/missing", headers=headers, json=payload).status_code
    assert (unauthorized, missing) == (401, 404)

    reset()
    greeting = {"role": "user", "content": "Hello."}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        truncated = call_llm([greeting], max_tokens=3)
    assert any('finish_reason="length"' in str(item.message) for item in caught)

    reset()
    without = call_llm([question])
    history = [{"role": "user", "content": "My name is Asha."},
               {"role": "assistant", "content": "Nice to meet you, Asha."}]
    with_history = call_llm([*history, question])
    assert (without, with_history) == ("I do not know your name.", "Your name is Asha.")

    reset()
    completions = [call_llm([greeting]) for _ in range(30)]
    calls = mock_llm._state["calls"]
    assert len(completions) == 30 and recovered_rate_limits == 3 and calls == 33
    return [
        {"Demo": "Missing authorization", "Result": unauthorized},
        {"Demo": "Wrong URL", "Result": missing},
        {"Demo": "Token cap of 3", "Result": f'{truncated!r}, finish_reason="length"'},
        {"Demo": "No chat history", "Result": without},
        {"Demo": "History supplied", "Result": with_history},
        {"Demo": "30 logical calls", "Result": f"{recovered_rate_limits} recovered 429s, {calls} posts"},
    ]


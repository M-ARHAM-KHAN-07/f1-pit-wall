"""One place that talks to the LLM. Also measures time and tokens for every call."""
import time

from functools import cache

from openai import OpenAI

from app.config import LLM_API_KEY, LLM_BASE_URL


@cache
def _client() -> OpenAI:
    """Created on first use, so the warehouse and charts work without an API key.

    The openai package works with any OpenAI-compatible API; base_url picks the provider.
    max_retries: automatically wait and retry if the free tier rate-limits us.
    """
    return OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, max_retries=5)


def chat(messages: list[dict], model: str, **kwargs) -> dict:
    """Send messages to the LLM. Returns the text plus how long it took and tokens used."""
    start = time.perf_counter()
    response = _client().chat.completions.create(model=model, temperature=0, messages=messages, **kwargs)
    usage = response.usage
    return {
        "text": (response.choices[0].message.content or "").strip(),
        "ms": round((time.perf_counter() - start) * 1000),
        "prompt_tokens": usage.prompt_tokens if usage else 0,
        "completion_tokens": usage.completion_tokens if usage else 0,
    }

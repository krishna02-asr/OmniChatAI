"""Language-model access: the Groq client, system prompt, streaming and small helper calls."""

import logging
from datetime import datetime
from typing import Iterator
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from groq import Groq

import config

log = logging.getLogger(__name__)

client = Groq(
    api_key=config.GROQ_API_KEY or "no-key-set",
    base_url=config.GROQ_BASE_URL,
    max_retries=2,
)


def is_reasoning_model(model: str) -> bool:
    return "gpt-oss" in model


def model_params(model: str, max_tokens: int = config.MAX_COMPLETION_TOKENS,
                 temperature: float = config.TEMPERATURE) -> dict:
    """Per-model request options. Reasoning settings are only valid on gpt-oss models."""
    params = {"max_completion_tokens": max_tokens, "temperature": temperature}
    if is_reasoning_model(model):
        params["reasoning_effort"] = config.REASONING_EFFORT
        params["include_reasoning"] = False
        # reasoning tokens count against the limit, so leave room for them
        params["max_completion_tokens"] = max_tokens + 1024
    elif model.startswith("qwen/"):
        params["reasoning_effort"] = "none"   # Qwen 3.x: instruct mode, answer without thinking
    return params


def strip_thinking(pieces: Iterator[str]) -> Iterator[str]:
    """Drop any <think>...</think> block from a streamed reply (safety net for Qwen models)."""
    buffer, inside = "", False
    for piece in pieces:
        buffer += piece
        while True:
            if inside:
                end = buffer.find("</think>")
                if end == -1:
                    buffer = buffer[-8:]          # keep a tail in case the tag is split
                    break
                buffer, inside = buffer[end + len("</think>"):].lstrip(), False
            else:
                start = buffer.find("<think>")
                if start == -1:
                    safe = len(buffer) - 7        # hold back a possible partial "<think>"
                    if safe > 0:
                        yield buffer[:safe]
                        buffer = buffer[safe:]
                    break
                if start:
                    yield buffer[:start]
                buffer, inside = buffer[start + len("<think>"):], True
    if buffer and not inside:
        yield buffer


def available_models() -> set:
    """Model IDs the API key can use. Empty set if the list cannot be fetched."""
    try:
        return {m.id for m in client.models.list().data}
    except Exception as exc:  # network or auth problem: don't block the app over it
        log.warning("Could not list Groq models: %s", exc)
        return set()


def build_system_prompt(style: str, timezone: str = config.DEFAULT_TIMEZONE,
                        summary: str = "", documents: tuple = ()) -> str:
    """Combine the chosen style, house rules, the user's local date, the uploaded documents
    and any earlier-chat summary."""
    try:
        tz = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        tz = ZoneInfo("UTC")
    now = datetime.now(tz).strftime("%A, %d %B %Y, %I:%M %p")
    parts = [
        config.ASSISTANT_STYLES[style],
        config.BASE_INSTRUCTIONS,
        f"The current date and time for the user is {now} ({tz.key}). Treat this as authoritative.",
    ]
    if documents:
        names = ", ".join(documents)
        parts.append(
            f"The user has uploaded these documents to this chat: {names}. Their content is given "
            "to you inside <documents> in the user's message, and you can read it. When the user "
            "says 'the document', 'the file', 'the PDF' or names the kind of document (for example "
            "'my resume'), they mean these files. Never say that you cannot see or open them."
        )
    if summary:
        parts.append(f"Summary of the earlier part of this conversation:\n{summary}")
    return "\n\n".join(parts)


def stream_reply(model: str, messages: list, web_search: bool = False) -> Iterator[str]:
    """Yield the reply in pieces as Groq produces it.

    With web_search, the gpt-oss model runs Groq's built-in browser_search tool on Groq's
    servers. That request is made without streaming and the finished answer is yielded.
    """
    log.info("Request: model=%s messages=%d web_search=%s", model, len(messages), web_search)
    if web_search:
        response = client.chat.completions.create(
            model=model, messages=messages, tools=[{"type": "browser_search"}],
            tool_choice="auto", **model_params(model),
        )
        yield response.choices[0].message.content or ""
        return
    stream = client.chat.completions.create(
        model=model, messages=messages, stream=True, **model_params(model)
    )

    def pieces():
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    yield from strip_thinking(pieces())


def complete(prompt: str, system: str = "", max_tokens: int = 300) -> str:
    """One short, non-streamed call on the fast model. Used for helper tasks."""
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    response = client.chat.completions.create(
        model=config.FAST_MODEL, messages=messages,
        **model_params(config.FAST_MODEL, max_tokens=max_tokens, temperature=0),
    )
    return (response.choices[0].message.content or "").strip()


def rewrite_query(history: list, question: str) -> str:
    """Turn a follow-up ("and the second one?") into a standalone search query.

    Falls back to the raw question if the call fails, so retrieval never breaks.
    """
    if not history:
        return question
    recent = "\n".join(f"- {q}" for q in history[-3:])
    try:
        rewritten = complete(
            f"Earlier questions:\n{recent}\n\nFollow-up: {question}\n\n"
            "Rewrite the follow-up as one standalone search query. Output only the query.",
            max_tokens=60,
        )
        return rewritten.strip('"') or question
    except Exception as exc:
        log.warning("Query rewrite failed, using raw question: %s", exc)
        return question


def summarize(transcript: str) -> str:
    """Compress older turns into a short summary that keeps facts, names and decisions."""
    try:
        return complete(
            transcript,
            system=(
                "Summarise this conversation in under 150 words. Keep facts, names, numbers, "
                "decisions and open questions. Write plain sentences."
            ),
            max_tokens=250,
        )
    except Exception as exc:
        log.warning("Summary failed: %s", exc)
        return ""


def ocr_image(data_url: str) -> str:
    """Read the text in a page image with the vision model."""
    response = client.chat.completions.create(
        model=config.VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "Transcribe all text on this page. Output only the text."},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }],
        **model_params(config.VISION_MODEL, max_tokens=2000, temperature=0),
    )
    return "".join(strip_thinking(iter([response.choices[0].message.content or ""]))).strip()
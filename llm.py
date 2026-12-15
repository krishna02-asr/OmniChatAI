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


def model_params(model: str) -> dict:
    """Per-model request options. Reasoning settings are only valid on gpt-oss models."""
    params = {"max_completion_tokens": config.MAX_COMPLETION_TOKENS}
    if is_reasoning_model(model):
        params["reasoning_effort"] = config.REASONING_EFFORT
        params["include_reasoning"] = False
    if not model.startswith("groq/compound"):
        params["temperature"] = config.TEMPERATURE
    return params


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


def stream_reply(model: str, messages: list) -> Iterator[str]:
    """Yield the reply in pieces as Groq produces it."""
    log.info("Request: model=%s messages=%d", model, len(messages))
    stream = client.chat.completions.create(
        model=model, messages=messages, stream=True, **model_params(model)
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def complete(prompt: str, system: str = "", max_tokens: int = 300) -> str:
    """One short, non-streamed call on the fast model. Used for helper tasks."""
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    response = client.chat.completions.create(
        model=config.FAST_MODEL, messages=messages, temperature=0,
        max_completion_tokens=max_tokens,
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
        temperature=0,
        max_completion_tokens=2000,
    )
    return (response.choices[0].message.content or "").strip()
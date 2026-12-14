"""Helpers for chat messages: content parsing, context trimming, export and speech text."""

import re

import config


def split_content(content):
    """Return (text, [image_data_urls]) for a message.

    A message's content is either a plain string or a list of OpenAI-style blocks
    (used when images are attached). This hides that difference from the rest of the app.
    """
    if isinstance(content, str):
        return content, []
    text, images = "", []
    for block in content:
        if block.get("type") == "text":
            text = block.get("text", "")
        elif block.get("type") == "image_url":
            url = block.get("image_url", {}).get("url")
            if url:
                images.append(url)
    return text, images


def build_content(text: str, images: list):
    """Inverse of split_content."""
    if not images:
        return text
    blocks = [{"type": "text", "text": text or "Describe this image."}]
    blocks += [{"type": "image_url", "image_url": {"url": url}} for url in images]
    return blocks


def estimate_tokens(content) -> int:
    """Cheap token estimate (about 4 characters per token, fixed cost per image)."""
    text, images = split_content(content)
    return len(text) // 4 + 4 + len(images) * config.IMAGE_TOKEN_COST


def without_images(message: dict) -> dict:
    """Replace image blocks with a short text note so old images are not re-uploaded."""
    text, images = split_content(message["content"])
    if images:
        note = "[1 image was shared earlier]" if len(images) == 1 else \
               f"[{len(images)} images were shared earlier]"
        text = f"{text} {note}".strip()
    return {"role": message["role"], "content": text}


def prepare_history(messages: list, budget: int = config.CONTEXT_TOKEN_BUDGET):
    """Return (messages_to_send, messages_dropped).

    Only the newest message keeps its images. Older turns are kept newest-first until the
    token budget is spent; whatever does not fit is returned separately for summarising.
    """
    if not messages:
        return [], []
    cleaned = [without_images(m) for m in messages[:-1]]
    cleaned.append({"role": messages[-1]["role"], "content": messages[-1]["content"]})

    kept, used = [], 0
    for message in reversed(cleaned):
        cost = estimate_tokens(message["content"])
        if kept and used + cost > budget:
            break
        kept.append(message)
        used += cost
    kept.reverse()

    # A conversation sent to the model should not start with an assistant turn.
    while len(kept) > 1 and kept[0]["role"] == "assistant":
        kept.pop(0)
    dropped = cleaned[: len(cleaned) - len(kept)]
    return kept, dropped


def transcript_text(messages: list) -> str:
    """Plain 'User: ... / Assistant: ...' text, used for summaries."""
    lines = []
    for m in messages:
        text, _ = split_content(m["content"])
        lines.append(f"{'User' if m['role'] == 'user' else 'Assistant'}: {text}")
    return "\n".join(lines)


def export_transcript(messages: list) -> str:
    """Render the conversation as plain text for download."""
    lines = []
    for message in messages:
        speaker = "You" if message["role"] == "user" else "Assistant"
        text, images = split_content(message["content"])
        if images:
            text = f"{text} [{len(images)} image(s) attached]".strip()
        lines.append(f"[{message.get('time', '')}] {speaker}: {text}")
    return "\n\n".join(lines)


_MD_PATTERNS = [
    (re.compile(r"```.*?```", re.S), " Code block omitted. "),
    (re.compile(r"`([^`]*)`"), r"\1"),
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), ""),
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),
    (re.compile(r"^\s*[-*+]\s+", re.M), ""),
    (re.compile(r"^\s*\d+\.\s+", re.M), ""),
    (re.compile(r"^\s*>\s?", re.M), ""),
    (re.compile(r"\|"), " "),
    (re.compile(r"^[\s:-]+$", re.M), ""),
    (re.compile(r"(\*\*|__|\*|_|~~)"), ""),
    (re.compile(r"\s+"), " "),
]


def speech_text(markdown: str, limit: int = config.MAX_TTS_CHARS) -> str:
    """Strip Markdown so TTS doesn't read symbols aloud, then cut at a sentence boundary."""
    text = markdown
    for pattern, repl in _MD_PATTERNS:
        text = pattern.sub(repl, text)
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    return cut[: end + 1] if end > limit // 3 else cut.rsplit(" ", 1)[0] + "."

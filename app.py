"""OmniChat: a document-grounded AI assistant.

This file contains the Streamlit interface and the orchestration of one chat turn.
Model access (llm.py), retrieval (rag.py), storage (storage.py), audio (audio.py) and
image handling (vision.py) live in their own modules.
"""

import asyncio
import hashlib
import logging
import re
import sys
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import groq
import streamlit as st

import audio
import config
import llm
import rag
import storage
import styles
import vision
from helpers import (build_content, export_transcript, prepare_history, speech_text,
                     split_content, transcript_text)

logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("omnichat")

st.set_page_config(page_title=config.APP_NAME, layout="centered", initial_sidebar_state="expanded")
styles.inject_css()


# ------------------------------------------------------------------
# Cached resources (shared by all sessions in this process)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading search models (first run only)")
def load_search_models() -> bool:
    rag.warm_up()
    return True


@st.cache_resource(ttl=3600, show_spinner=False)
def models_on_account() -> set:
    return llm.available_models()


def ocr_page(png_bytes: bytes) -> str:
    return llm.ocr_image(vision.to_data_url(png_bytes, "image/png"))


@st.cache_resource(show_spinner=False, max_entries=64)
def index_file(name: str, digest: str, _data: bytes) -> rag.DocumentIndex:
    """Index a file once per content hash; re-uploads and page refreshes reuse it."""
    return rag.build_index(name, _data, ocr=ocr_page)


# ------------------------------------------------------------------
# State
# ------------------------------------------------------------------
def init_state() -> None:
    defaults = {
        "chat_id": storage.new_chat_id(),
        "messages": [],
        "style": config.DEFAULT_STYLE,
        "speak_replies": False,
        "web_search": False,
        "last_audio_hash": None,
        "docs": {},              # content hash -> DocumentIndex
        "corpus": None,          # (hash key, rag.Corpus)
        "pending_prompt": None,  # suggested prompt that was clicked
        "pending_turn": None,    # (text, images) to send on this run (retry)
        "failed_turn": None,     # {"text", "images", "error"} after a failed request
        "regenerate": False,
        "summaries": {},         # transcript hash -> summary of dropped turns
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def user_timezone() -> str:
    tz = getattr(st.context, "timezone", None) or config.DEFAULT_TIMEZONE
    try:
        ZoneInfo(tz)
        return tz
    except (ZoneInfoNotFoundError, ValueError):
        return config.DEFAULT_TIMEZONE


def now_label() -> str:
    return datetime.now(ZoneInfo(user_timezone())).strftime("%I:%M %p")


def start_new_chat(chat_id: str = None, messages: list = None) -> None:
    st.session_state.chat_id = chat_id or storage.new_chat_id()
    st.session_state.messages = messages or []
    st.session_state.failed_turn = None
    st.session_state.pending_turn = None
    st.session_state.regenerate = False
    st.session_state.last_audio_hash = None
    st.session_state.summaries = {}


def recover_interrupted_turn() -> None:
    """If the last stored message is an unanswered user message (Stop was pressed or the
    script was cut off), take it out of the history and offer it for retry."""
    messages = st.session_state.messages
    if messages and messages[-1]["role"] == "user" and not st.session_state.failed_turn:
        text, images = split_content(messages.pop()["content"])
        st.session_state.failed_turn = {"text": text, "images": images, "error": "The reply was stopped."}


def get_corpus():
    indexes = list(st.session_state.docs.values())
    key = tuple(sorted(st.session_state.docs))
    cached = st.session_state.corpus
    if cached is None or cached[0] != key:
        st.session_state.corpus = (key, rag.Corpus.from_indexes(indexes))
    return st.session_state.corpus[1]


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
def sync_documents(files) -> None:
    """Keep the index in step with the uploader, keyed by file content (not file name)."""
    current = {}
    for uploaded in files or []:
        data = uploaded.getvalue()
        digest = rag.file_digest(data)
        current[digest] = (uploaded.name, data)

    for digest in list(st.session_state.docs):
        if digest not in current:
            del st.session_state.docs[digest]

    for digest, (name, data) in current.items():
        if digest in st.session_state.docs:
            continue
        with st.spinner(f"Indexing {name}"):
            try:
                st.session_state.docs[digest] = index_file(name, digest, data)
            except Exception as exc:
                log.exception("Indexing failed for %s", name)
                st.error(f"{name} could not be read. {exc}")

    for index in st.session_state.docs.values():
        note = f"{index.name} ({len(index.chunks)} passages"
        note += f", {index.ocr_pages} pages via OCR)" if index.ocr_pages else ")"
        styles.sidebar_note(note)


def render_chat_list() -> None:
    """Saved chats, newest first. The open chat is shown disabled and can be deleted."""
    chats = storage.list_chats()
    if chats:
        styles.sidebar_note("Recent chats")
    for chat_id, title in chats:
        active = chat_id == st.session_state.chat_id
        if st.button(title, key=f"open-{chat_id}", disabled=active, help=title):
            start_new_chat(chat_id, storage.load_chat(chat_id))
            st.rerun()
    if any(chat_id == st.session_state.chat_id for chat_id, _ in chats):
        if st.button("Delete this chat", key="delete-chat"):
            storage.delete_chat(st.session_state.chat_id)
            start_new_chat()
            st.rerun()


def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="side-title">OmniChat</div>', unsafe_allow_html=True)
        styles.sidebar_note("Document-grounded assistant")

        styles.sidebar_section("Conversation")
        left, right = st.columns(2)
        with left:
            if st.button("New chat"):
                start_new_chat()
                st.rerun()
        with right:
            st.download_button(
                "Export",
                data=export_transcript(st.session_state.messages),
                file_name="conversation.txt",
                disabled=not st.session_state.messages,
            )
        render_chat_list()

        styles.sidebar_section("Assistant")
        st.selectbox("Response style", list(config.ASSISTANT_STYLES), key="style")
        st.toggle("Search the web", key="web_search",
                  help=f"Answers use {config.WEB_MODEL}, which can look things up online.")
        st.toggle("Read replies aloud", key="speak_replies")

        styles.sidebar_section("Documents")
        files = st.file_uploader(
            "Upload PDF or text files", type=config.DOCUMENT_TYPES, accept_multiple_files=True,
        )
        sync_documents(files)

        styles.sidebar_section("Voice message")
        audio_value = st.audio_input("Record a message", label_visibility="collapsed")

        if not config.GROQ_API_KEY:
            st.error("GROQ_API_KEY is not set. Add it to a .env file next to app.py and restart.")
        else:
            available = models_on_account()
            wanted = {config.CHAT_MODEL, config.FAST_MODEL, config.VISION_MODEL, config.WEB_MODEL}
            missing = sorted(wanted - available) if available else []
            if missing:
                st.warning("Not available on your Groq account: " + ", ".join(missing)
                           + ". Change the model names in .env.")
    return audio_value


# ------------------------------------------------------------------
# Input
# ------------------------------------------------------------------
def consume_voice(audio_value):
    """Transcribe a new recording once; ignore it on later reruns."""
    if audio_value is None:
        return None
    data = audio_value.getvalue()
    digest = hashlib.md5(data).hexdigest()
    if digest == st.session_state.last_audio_hash:
        return None
    st.session_state.last_audio_hash = digest
    with st.spinner("Transcribing voice message"):
        try:
            return audio.transcribe(data)
        except Exception as exc:
            log.exception("Transcription failed")
            st.error(f"The voice message could not be transcribed. {exc}")
    return None


def read_input(voice_text):
    """Return (text, [image_data_urls]) from the chat box, a retry, a suggestion or voice."""
    submitted = st.chat_input(
        "Ask a question or attach images",
        accept_file="multiple",
        file_type=config.IMAGE_TYPES,
        submit_mode="stop",   # the send button becomes a Stop button while a reply streams
    )
    if submitted:
        text = (submitted.text or "").strip()
        images = []
        files = list(submitted.files or [])
        if len(files) > config.MAX_IMAGES:
            st.warning(f"Only the first {config.MAX_IMAGES} images are used.")
        for image in files[: config.MAX_IMAGES]:
            raw = image.getvalue()
            if len(raw) > config.MAX_IMAGE_BYTES:
                st.error(f"{image.name} is larger than 19 MB and was skipped.")
                continue
            images.append(vision.to_data_url(raw, image.type or "image/jpeg"))
        st.session_state.failed_turn = None
        return text, images
    if st.session_state.pending_turn:
        text, images = st.session_state.pending_turn
        st.session_state.pending_turn = None
        return text, images
    if st.session_state.pending_prompt:
        text = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        return text, []
    if voice_text:
        return voice_text, []
    return None, []


# ------------------------------------------------------------------
# Rendering
# ------------------------------------------------------------------
def render_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            if isinstance(source, str):       # chats saved by older versions
                st.text(source)
                continue
            st.markdown(f"**{source['label']}**  \nrelevance {source['score']:.2f}, "
                        f"similarity {source['dense']:.2f}")
            st.caption(re.sub(r"([\\`*_#\[\]|>~])", r"\\\1", source["text"]))


def render_message(message) -> None:
    with st.chat_message(message["role"]):
        text, images = split_content(message["content"])
        if images:
            cols = st.columns(min(len(images), 3))
            for i, url in enumerate(images):
                cols[i % len(cols)].image(url, width=220)
        if text:
            st.markdown(text)
        render_sources(message.get("sources"))


def render_suggestions() -> None:
    for prompt in config.SUGGESTED_PROMPTS:
        if st.button(prompt, key=f"suggest-{prompt}"):
            st.session_state.pending_prompt = prompt
            st.rerun()


def render_failed_turn() -> None:
    failed = st.session_state.failed_turn
    if not failed:
        return
    st.error(failed["error"])
    if st.button("Retry", key="retry"):
        st.session_state.pending_turn = (failed["text"], failed["images"])
        st.session_state.failed_turn = None
        st.rerun()


def render_regenerate() -> None:
    messages = st.session_state.messages
    if messages and messages[-1]["role"] == "assistant":
        if st.button("Regenerate", key="regenerate-btn"):
            messages.pop()
            st.session_state.regenerate = True
            st.rerun()


# ------------------------------------------------------------------
# One chat turn
# ------------------------------------------------------------------
def summary_for(dropped: list) -> str:
    """Summarise turns that no longer fit the context budget (cached per transcript)."""
    if not dropped:
        return ""
    transcript = transcript_text(dropped)
    key = hashlib.sha1(transcript.encode()).hexdigest()
    if key not in st.session_state.summaries:
        st.session_state.summaries[key] = llm.summarize(transcript)
    return st.session_state.summaries[key]


def retrieve_for(text: str) -> list:
    corpus = get_corpus()
    if corpus is None or not text:
        return []
    earlier = [
        split_content(m["content"])[0]
        for m in st.session_state.messages[:-1]
        if m["role"] == "user"
    ]
    query = llm.rewrite_query([q for q in earlier if q], text)
    log.info("Search query: %s", query)
    return rag.retrieve(query, corpus)


def fail_turn(error: str) -> None:
    """Remove the unanswered user message so history never has two user turns in a row."""
    message = st.session_state.messages.pop()
    text, images = split_content(message["content"])
    st.session_state.failed_turn = {"text": text, "images": images, "error": error}
    st.rerun()


def run_assistant() -> None:
    """Answer the last user message in st.session_state.messages."""
    last = st.session_state.messages[-1]
    text, images = split_content(last["content"])

    if images:
        model = config.VISION_MODEL
    elif st.session_state.web_search:
        model = config.WEB_MODEL
    else:
        model = config.CHAT_MODEL

    hits = retrieve_for(text)
    history, dropped = prepare_history(st.session_state.messages)
    if hits:
        history[-1] = {"role": "user", "content": build_content(rag.format_context(hits) + text, images)}

    system = llm.build_system_prompt(st.session_state.style, user_timezone(), summary_for(dropped))
    api_messages = [{"role": "system", "content": system}] + history
    sources = [
        {"label": h.chunk.label, "score": h.score, "dense": h.dense, "text": h.chunk.text}
        for h in hits
    ]

    reply = ""
    try:
        with st.chat_message("assistant"):
            reply = st.write_stream(llm.stream_reply(model, api_messages))
            render_sources(sources)
    except groq.AuthenticationError:
        fail_turn("The Groq API key is missing or invalid. Set GROQ_API_KEY in .env and restart.")
    except groq.RateLimitError:
        fail_turn("Groq's rate limit was reached. Wait a moment, then retry.")
    except groq.APIConnectionError:
        fail_turn("Groq could not be reached. Check your internet connection.")
    except groq.NotFoundError:
        fail_turn(f"The model '{model}' was not found on your Groq account. Change it in .env.")
    except groq.APIStatusError as exc:
        log.exception("Groq API error")
        fail_turn(f"Groq returned an error (status {exc.status_code}). Retry shortly.")
    except Exception as exc:
        log.exception("Request failed")
        fail_turn(f"The request failed. {exc}")

    if not reply:
        fail_turn("The model returned an empty response.")

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "time": now_label(), "sources": sources}
    )
    storage.save_chat(st.session_state.chat_id, st.session_state.messages)
    render_regenerate()

    if st.session_state.speak_replies:
        with st.spinner("Generating audio"):
            try:
                st.audio(audio.synthesize(speech_text(reply)), format="audio/wav", autoplay=True)
            except Exception as exc:
                log.exception("TTS failed")
                st.warning(f"Audio playback is unavailable. {exc}")


def handle_turn(user_text: str, images: list) -> None:
    user_message = {
        "role": "user",
        "content": build_content(user_text, images),
        "time": now_label(),
    }
    st.session_state.messages.append(user_message)
    render_message(user_message)
    run_assistant()


# ------------------------------------------------------------------
# Page
# ------------------------------------------------------------------
def main() -> None:
    init_state()
    load_search_models()
    recover_interrupted_turn()

    audio_value = render_sidebar()
    voice_text = consume_voice(audio_value)

    active_model = config.WEB_MODEL if st.session_state.web_search else config.CHAT_MODEL
    styles.render_header(active_model.split("/")[-1], len(st.session_state.docs))

    # Read input first so the empty state never flashes above a new conversation.
    user_text, images = read_input(voice_text)
    has_turn = bool(user_text or images)

    for message in st.session_state.messages:
        render_message(message)

    if has_turn:
        handle_turn(user_text, images)
    elif st.session_state.regenerate:
        st.session_state.regenerate = False
        run_assistant()
    elif st.session_state.failed_turn:
        render_failed_turn()
    elif not st.session_state.messages:
        styles.render_empty_state()
        render_suggestions()
    else:
        render_regenerate()


main()

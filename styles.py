"""Visual layer: global CSS and the few custom layout components.

Design tokens
    ink      #12202B   text
    petrol   #0E6B72   accent (focus, primary actions, links)
    mist     #F3F5F6   sidebar surface
    rule     #D9DEE2   hairlines
    tint     #E6F0F1   user message background
Type: IBM Plex Sans for the interface, IBM Plex Mono for code.
"""

from html import escape

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
    --ink: #12202B;
    --muted: #5C6B76;
    --petrol: #0E6B72;
    --mist: #F3F5F6;
    --rule: #D9DEE2;
    --tint: #E6F0F1;
}

.stApp { font-family: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; color: var(--ink); }
button, input, textarea { font-family: inherit; }
code, pre, [data-testid="stCode"] * { font-family: 'IBM Plex Mono', ui-monospace, Consolas, monospace; }

/* Remove default Streamlit chrome (toolbar is left alone so the sidebar arrow stays reachable) */
[data-testid="stDecoration"], footer { display: none; }
header[data-testid="stHeader"] { background: transparent; }

/* Reading column */
.block-container { max-width: 800px; padding-top: 2rem; padding-bottom: 7rem; }

/* Header */
.app-header {
    display: flex; justify-content: space-between; align-items: baseline;
    padding-bottom: 0.9rem; margin-bottom: 1.6rem; border-bottom: 1px solid var(--rule);
}
.app-title { font-size: 1.35rem; font-weight: 600; letter-spacing: -0.01em; }
.app-meta { font-size: 0.85rem; color: var(--muted); text-align: right; }
.app-meta strong { color: var(--ink); font-weight: 500; }

/* Messages: assistant replies sit flat on the page, user messages are tinted */
[data-testid="stChatMessage"] {
    background: transparent; padding: 0.9rem 0; gap: 0.9rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"], [data-testid="chatAvatarIcon-user"]) {
    background: var(--tint); border-radius: 10px; padding: 0.9rem 1.1rem;
}
[data-testid="stChatMessage"] p { line-height: 1.65; }

/* Empty state */
.empty-state { padding: 2.2rem 0 1rem; max-width: 560px; }
.empty-state h2 { font-size: 1.5rem; font-weight: 600; letter-spacing: -0.01em; margin: 0 0 0.6rem; }
.empty-state p { color: var(--muted); line-height: 1.6; margin: 0 0 1.4rem; }

/* Sidebar */
section[data-testid="stSidebar"] { background: var(--mist); border-right: 1px solid var(--rule); }
.side-title { font-size: 1.05rem; font-weight: 600; margin-bottom: 0.1rem; }
.side-section {
    font-size: 0.9rem; font-weight: 600; margin: 1.5rem 0 0.5rem;
    padding-top: 1rem; border-top: 1px solid var(--rule);
}
.side-note { font-size: 0.82rem; color: var(--muted); line-height: 1.5; margin: 0.15rem 0; }

/* Controls */
.stButton > button, .stDownloadButton > button {
    border-radius: 6px; border: 1px solid var(--rule); background: #fff;
    font-weight: 500; color: var(--ink); width: 100%;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--petrol); color: var(--petrol); }
[data-testid="stChatInput"] { border-radius: 10px; }
button:focus-visible, textarea:focus-visible, input:focus-visible { outline: 2px solid var(--petrol); outline-offset: 2px; }

/* Composer: [+] [message box] pinned to the bottom, like modern chat apps */
.st-key-composer { align-items: flex-end; max-width: 800px; margin: 0 auto; }
.st-key-composer [data-testid="stChatInput"] { flex: 1 1 auto; min-width: 0; }
.st-key-attach-menu { flex: 0 0 auto; }
.st-key-attach-menu button {
    width: 2.75rem; height: 2.75rem; min-height: 2.75rem; padding: 0;
    border-radius: 50%; border: 1px solid var(--rule); background: #fff; color: var(--ink);
    justify-content: center; transition: border-color .15s, color .15s, background .15s;
}
.st-key-attach-menu button:hover, .st-key-attach-menu button[aria-expanded="true"] {
    border-color: var(--petrol); color: var(--petrol); background: var(--tint);
}
.st-key-attach-menu button [data-testid="stIconMaterial"] { font-size: 1.35rem; }
/* hide the dropdown chevron so the trigger is a clean round + */
.st-key-attach-menu button div[aria-hidden="true"] { display: none; }

/* Attachment menu panel */
[data-testid="stPopoverBody"]:has(.st-key-attach-panel) { width: 340px; max-width: calc(100vw - 2rem); padding: 0.6rem; }
.st-key-attach-panel { gap: 0.35rem; }
[class*="st-key-attach-item-"] { padding-top: 0.55rem; border-top: 1px solid var(--rule); }
.st-key-attach-item-image { padding-top: 0; border-top: none; }
[class*="st-key-attach-item-"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
[class*="st-key-attach-item-"] p { margin: 0 !important; font-size: 0.92rem; line-height: 1.4; }
[class*="st-key-attach-item-"] [data-testid="stIconMaterial"] { color: var(--petrol); vertical-align: -0.2em; }
.attach-hint { display: block; font-size: 0.78rem; color: var(--muted); padding-left: 1.6rem; line-height: 1.35; }

/* compact dropzones: a single "Browse" line instead of the large drag-and-drop box */
.st-key-attach-panel [data-testid="stFileUploaderDropzone"] {
    padding: 0.35rem 0.6rem; min-height: 0; border: 1px dashed var(--rule); border-radius: 8px; background: var(--mist);
}
.st-key-attach-panel [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--petrol); }
.st-key-attach-panel [data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
.st-key-attach-panel [data-testid="stFileUploaderDropzone"] button { width: 100%; }
.st-key-attach-panel [data-testid="stAudioInput"] { margin-top: 0.1rem; }

/* Chips above the composer */
.chip-row { display: flex; flex-wrap: wrap; gap: 0.4rem; max-width: 800px; margin: 0 auto 0.3rem; }
.chip {
    display: inline-flex; align-items: center; gap: 0.4rem; max-width: 100%;
    padding: 0.2rem 0.6rem 0.2rem 0.25rem; border: 1px solid var(--rule); border-radius: 999px;
    background: #fff; font-size: 0.8rem; color: var(--ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.chip-kind { background: var(--tint); color: var(--petrol); font-weight: 600; font-size: 0.68rem; padding: 0.1rem 0.4rem; border-radius: 999px; }
.chip-meta { color: var(--muted); }
.st-key-image-chips { max-width: 800px; margin: 0 auto 0.3rem; }
.st-key-image-chips img { border-radius: 6px; border: 1px solid var(--rule); height: 44px; object-fit: cover; }
.st-key-image-chips .stButton > button { width: auto; border: none; background: transparent; }

@media (max-width: 640px) {
    .st-key-attach-menu button { width: 2.4rem; height: 2.4rem; min-height: 2.4rem; }
    .chip { font-size: 0.75rem; }
    .block-container { padding-left: 1rem; padding-right: 1rem; }
}

/* Source citations */
[data-testid="stExpander"] { border: 1px solid var(--rule); border-radius: 8px; background: #fff; }
[data-testid="stExpander"] summary { font-size: 0.88rem; color: var(--muted); }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def render_header(model: str, document_count: int) -> None:
    """Top bar: product name on the left, what the assistant is answering from on the right."""
    if document_count:
        noun = "document" if document_count == 1 else "documents"
        status = f"Answering from <strong>{document_count} {noun}</strong>"
    else:
        status = "No documents loaded, answering from general knowledge"
    st.markdown(
        f'<div class="app-header"><div class="app-title">OmniChat</div>'
        f'<div class="app-meta">{status}<br>Model: {escape(model)}</div></div>',
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    st.markdown(
        '<div class="empty-state"><h2>Ask about your documents, or anything else</h2>'
        "<p>Use the + button next to the message box to upload PDF or text files and get "
        "answers drawn from your own material, with the source of each answer shown. "
        "The same menu attaches images and records voice messages.</p></div>",
        unsafe_allow_html=True,
    )


def sidebar_section(title: str) -> None:
    st.markdown(f'<div class="side-section">{escape(title)}</div>', unsafe_allow_html=True)


def sidebar_note(text: str) -> None:
    st.markdown(f'<div class="side-note">{escape(text)}</div>', unsafe_allow_html=True)
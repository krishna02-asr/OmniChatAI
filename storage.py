"""Conversation storage in SQLite, so chats survive a page refresh or restart."""

import json
import sqlite3
import time
import uuid
from contextlib import closing

import config
from helpers import split_content

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created REAL NOT NULL,
    updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    time TEXT,
    sources TEXT,
    PRIMARY KEY (chat_id, position)
);
"""


def _connect(path: str = config.DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(_SCHEMA)
    return conn


def new_chat_id() -> str:
    return uuid.uuid4().hex


def make_title(first_user_text: str) -> str:
    title = " ".join((first_user_text or "Image chat").split())
    return title[:57] + "..." if len(title) > 60 else title


def save_chat(chat_id: str, messages: list, path: str = config.DB_PATH) -> None:
    """Write the full conversation (it is small, so a rewrite keeps the code simple)."""
    if not messages:
        return
    first_user = next((m for m in messages if m["role"] == "user"), None)
    text = split_content(first_user["content"])[0] if first_user else ""
    now = time.time()
    with closing(_connect(path)) as conn, conn:
        conn.execute(
            "INSERT INTO chats (id, title, created, updated) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET updated = excluded.updated",
            (chat_id, make_title(text), now, now),
        )
        conn.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
        conn.executemany(
            "INSERT INTO messages (chat_id, position, role, content, time, sources) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (chat_id, i, m["role"], json.dumps(m["content"]), m.get("time", ""),
                 json.dumps(m.get("sources") or []))
                for i, m in enumerate(messages)
            ],
        )


def load_chat(chat_id: str, path: str = config.DB_PATH) -> list:
    with closing(_connect(path)) as conn:
        rows = conn.execute(
            "SELECT role, content, time, sources FROM messages WHERE chat_id = ? ORDER BY position",
            (chat_id,),
        ).fetchall()
    return [
        {"role": role, "content": json.loads(content), "time": t or "",
         "sources": json.loads(sources or "[]")}
        for role, content, t, sources in rows
    ]


def list_chats(limit: int = config.RECENT_CHATS_SHOWN, path: str = config.DB_PATH) -> list:
    """Return [(chat_id, title)] newest first."""
    with closing(_connect(path)) as conn:
        return conn.execute(
            "SELECT id, title FROM chats ORDER BY updated DESC LIMIT ?", (limit,)
        ).fetchall()


def delete_chat(chat_id: str, path: str = config.DB_PATH) -> None:
    with closing(_connect(path)) as conn, conn:
        conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))

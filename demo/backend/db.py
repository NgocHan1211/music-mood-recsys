"""SQLite storage for accounts, sessions, tracks and listening activity."""

import hashlib
import secrets
import sqlite3
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, email TEXT NOT NULL UNIQUE, password TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
    expires INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS tracks (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, artist TEXT NOT NULL,
    preview TEXT NOT NULL, spotify TEXT NOT NULL, mood TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS plays (
    id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
    track_id TEXT NOT NULL REFERENCES tracks(id), played_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS plays_by_user ON plays(user_id, id);
CREATE INDEX IF NOT EXISTS plays_by_date ON plays(played_at);
"""


@contextmanager
def connect(path):
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            yield connection
    finally:
        connection.close()


def initialize(path, tracks):
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as connection:
        connection.executescript(SCHEMA)
        connection.executemany("""
            INSERT INTO tracks (id,title,artist,preview,spotify,mood)
            VALUES (:id,:title,:artist,:preview,:spotify,:mood)
            ON CONFLICT(id) DO UPDATE SET title=excluded.title, artist=excluded.artist,
            preview=excluded.preview, spotify=excluded.spotify, mood=excluded.mood
        """, tracks)


def password_hash(password, salt=None):
    salt = salt or secrets.token_hex(16)
    derived = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1)
    return f"{salt}:{derived.hex()}"


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()

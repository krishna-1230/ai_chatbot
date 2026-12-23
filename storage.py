"""SQLite storage for accounts and chat messages."""
import sqlite3
from contextlib import closing

from werkzeug.security import check_password_hash, generate_password_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    email TEXT NOT NULL,
    password_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    user_text TEXT NOT NULL,
    reply TEXT NOT NULL,
    archived INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS messages_by_user ON messages(user_id, archived);
"""

# Checked when a username does not exist, so both failures take about as long.
_DUMMY_HASH = generate_password_hash("no such account")


class Storage:
    def __init__(self, path):
        self.path = path
        with closing(self._connect()) as db:
            db.executescript(SCHEMA)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def _run(self, sql, *args):
        with closing(self._connect()) as db:
            cursor = db.execute(sql, args)
            return cursor.fetchall(), cursor.lastrowid

    def create_user(self, username, email, password):
        """Return the new user's id, or None if the username is taken."""
        try:
            _, user_id = self._run(
                "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
                username, email, generate_password_hash(password))
        except sqlite3.IntegrityError:
            return None
        return user_id

    def authenticate(self, username, password):
        """Return the user's id if the password matches, else None."""
        rows, _ = self._run("SELECT id, password_hash FROM users WHERE username = ?", username)
        user_id, password_hash = rows[0] if rows else (None, _DUMMY_HASH)
        return user_id if check_password_hash(password_hash, password) else None

    def username(self, user_id):
        rows, _ = self._run("SELECT username FROM users WHERE id = ?", user_id)
        return rows[0][0] if rows else None

    def add_message(self, user_id, user_text, reply):
        self._run("INSERT INTO messages (user_id, user_text, reply) VALUES (?, ?, ?)",
                  user_id, user_text, reply)

    def messages(self, user_id, archived=False):
        rows, _ = self._run(
            "SELECT user_text, reply FROM messages WHERE user_id = ? AND archived = ? ORDER BY id",
            user_id, int(archived))
        return rows

    def archive_chat(self, user_id):
        self._run("UPDATE messages SET archived = 1 WHERE user_id = ?", user_id)

    def clear_history(self, user_id):
        self._run("DELETE FROM messages WHERE user_id = ? AND archived = 1", user_id)

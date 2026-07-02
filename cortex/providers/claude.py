"""Claude Code ingestion providers.

Two providers live here:

* ``ClaudeProjectsProvider`` (the default, registered as "claude") walks
  ``~/.claude/projects/<encoded-cwd>/<sessionId>.jsonl`` — the per-session
  transcripts that both the Claude Code CLI and the Claude desktop app write.
  Each file is tracked by a (path, byte_offset, mtime) cursor stored in the
  ``ingest_state`` SQLite table so re-ingest is idempotent and resumable.

* ``ClaudeHistoryProvider`` is the legacy ``~/.claude/history.jsonl`` reader.
  Modern Claude Code releases stopped writing to that file, so it is kept only
  for tests and for users still on older versions. It is no longer the
  registered default.

Desktop-app session metadata (title, model, scheduled-task id, permission
mode) lives in ``%APPDATA%\\Claude\\claude-code-sessions\\<userId>\\<workspaceId>\\local_*.json``
and is loaded once per ingest run and joined onto entries by ``cliSessionId``,
populating the ``claude_session_metadata`` table.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sqlite3
from pathlib import Path
from typing import Iterator, Optional

from cortex.config import HISTORY_PATH, PROJECTS_DIR, STATE_PATH
from cortex.providers import register
from cortex.providers.base import IngestEntry

log = logging.getLogger(__name__)

MIN_CONTENT_LEN = 10

# ---------------------------------------------------------------------------
# Desktop-app metadata location
# ---------------------------------------------------------------------------


def _default_desktop_sessions_dir() -> Optional[Path]:
    """Return the desktop app's claude-code-sessions root, or None if absent."""
    if platform.system() == "Windows":
        appdata = os.environ.get("APPDATA")
        if not appdata:
            return None
        root = Path(appdata) / "Claude" / "claude-code-sessions"
    elif platform.system() == "Darwin":
        root = Path.home() / "Library" / "Application Support" / "Claude" / "claude-code-sessions"
    else:
        root = Path.home() / ".config" / "Claude" / "claude-code-sessions"
    return root if root.exists() else None


def _load_desktop_metadata(desktop_sessions_dir: Optional[Path]) -> dict[str, dict]:
    """Read every desktop-app session metadata JSON, key by cliSessionId.

    Returns a map {cliSessionId: {title, model, permissionMode, scheduledTaskId,
    sessionType, processName, source}} suitable for the
    ``claude_session_metadata`` table.
    """
    if desktop_sessions_dir is None or not desktop_sessions_dir.exists():
        return {}

    out: dict[str, dict] = {}
    for fp in desktop_sessions_dir.rglob("local_*.json"):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        cli_id = data.get("cliSessionId")
        if not cli_id:
            continue
        out[cli_id] = {
            "title": data.get("title"),
            "model": data.get("model"),
            "permission_mode": data.get("permissionMode"),
            "scheduled_task_id": data.get("scheduledTaskId"),
            "session_type": data.get("sessionType"),
            "process_name": data.get("processName"),
            "source": "desktop_app",
        }
    return out


def _ensure_metadata_table(conn: sqlite3.Connection) -> None:
    """Create the claude_session_metadata table if missing."""
    conn.execute(
        """CREATE TABLE IF NOT EXISTS claude_session_metadata (
            session_id TEXT PRIMARY KEY,
            title TEXT,
            model TEXT,
            permission_mode TEXT,
            scheduled_task_id TEXT,
            session_type TEXT,
            process_name TEXT,
            source TEXT,
            updated_at TEXT DEFAULT (datetime('now'))
        )"""
    )


def _upsert_session_metadata(conn: sqlite3.Connection, session_id: str, meta: dict) -> None:
    conn.execute(
        """INSERT INTO claude_session_metadata
              (session_id, title, model, permission_mode, scheduled_task_id,
               session_type, process_name, source, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
           ON CONFLICT(session_id) DO UPDATE SET
              title=excluded.title,
              model=excluded.model,
              permission_mode=excluded.permission_mode,
              scheduled_task_id=excluded.scheduled_task_id,
              session_type=excluded.session_type,
              process_name=excluded.process_name,
              source=excluded.source,
              updated_at=datetime('now')""",
        (
            session_id,
            meta.get("title"),
            meta.get("model"),
            meta.get("permission_mode"),
            meta.get("scheduled_task_id"),
            meta.get("session_type"),
            meta.get("process_name"),
            meta.get("source"),
        ),
    )


# ---------------------------------------------------------------------------
# Cursor state in ingest_state table
# ---------------------------------------------------------------------------


def _cursor_key(session_path: Path) -> str:
    """Key used in ingest_state for a session file's cursor."""
    return f"claude:projects:{session_path.name}"


def _get_cursor(conn: sqlite3.Connection, session_path: Path) -> tuple[int, float]:
    """Return (byte_offset, mtime) for a session file, or (0, 0) if unseen."""
    row = conn.execute(
        "SELECT value FROM ingest_state WHERE key = ?", (_cursor_key(session_path),)
    ).fetchone()
    if not row:
        return (0, 0.0)
    try:
        d = json.loads(row[0])
        return int(d.get("byte_offset", 0)), float(d.get("mtime", 0.0))
    except (json.JSONDecodeError, TypeError, ValueError):
        return (0, 0.0)


def _set_cursor(conn: sqlite3.Connection, session_path: Path, byte_offset: int, mtime: float) -> None:
    payload = json.dumps({"byte_offset": byte_offset, "mtime": mtime})
    conn.execute(
        "INSERT INTO ingest_state (key, value, updated_at) VALUES (?, ?, datetime('now')) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=datetime('now')",
        (_cursor_key(session_path), payload),
    )


# ---------------------------------------------------------------------------
# Helpers for content extraction
# ---------------------------------------------------------------------------


def _project_name_from_dir(dir_name: str) -> str:
    """``C--Users-aargo-Development-cortex`` -> ``cortex``.

    The Claude Code CLI encodes the absolute cwd by replacing path separators
    and colons with hyphens. The deepest path segment is the project name.
    """
    return dir_name.rsplit("-", 1)[-1] if "-" in dir_name else dir_name


def _is_user_prompt_line(d: dict) -> bool:
    """True if this JSONL row is a real user prompt we should ingest.

    Filters out tool results (content as a list), system-injected messages
    (command-message / command-name tags, system-reminder tags), and short
    fragments below ``MIN_CONTENT_LEN``.
    """
    if d.get("type") != "user":
        return False
    msg = d.get("message", {})
    if not isinstance(msg, dict):
        return False
    if msg.get("role") and msg.get("role") != "user":
        return False
    content = msg.get("content")
    if not isinstance(content, str):
        return False
    stripped = content.strip()
    if len(stripped) < MIN_CONTENT_LEN:
        return False
    # Skip CLI-injected system messages that aren't real user thoughts.
    if stripped.startswith("<command-name>") or stripped.startswith("<command-message>"):
        return False
    if stripped.startswith("Caveat: The messages below"):
        return False
    return True


def _counts_as_session_turn(d: dict) -> bool:
    """True if the session parser counts this row as a user turn.

    Mirrors ``cortex.sessions.read_session_turns()``: any user row whose
    content is a non-empty string advances the turn index — including short
    fragments and CLI-injected rows that ``_is_user_prompt_line`` skips for
    ingestion. Keeping this in sync is what makes stored ``turn_index``
    values valid lookups into the session parser's output.
    """
    msg = d.get("message", {})
    if not isinstance(msg, dict):
        return False
    if d.get("type") != "user" and msg.get("role") != "user":
        return False
    content = msg.get("content")
    return isinstance(content, str) and bool(content.strip())


# ---------------------------------------------------------------------------
# New default provider — reads ~/.claude/projects/**/*.jsonl
# ---------------------------------------------------------------------------


class ClaudeProjectsProvider:
    """Ingest user prompts from per-session JSONL transcripts.

    Walks ``projects_dir/<encoded-cwd>/<sessionId>.jsonl`` (the CLI's per-session
    transcript files, also written by the Claude desktop app), tracks per-file
    byte cursors in the ``ingest_state`` table for incremental ingest, and
    enriches each session with desktop-app metadata when available.
    """

    name = "claude"

    def __init__(
        self,
        projects_dir: Optional[Path] = None,
        desktop_sessions_dir: Optional[Path] = None,
    ):
        self.projects_dir = Path(projects_dir) if projects_dir else PROJECTS_DIR
        # Use _default_desktop_sessions_dir() to autodetect; tests can pass an
        # explicit path. None means "skip metadata enrichment".
        if desktop_sessions_dir is not None:
            self.desktop_sessions_dir = Path(desktop_sessions_dir)
        else:
            self.desktop_sessions_dir = _default_desktop_sessions_dir()

    def detect(self) -> bool:
        if not self.projects_dir.exists():
            return False
        try:
            next(self.projects_dir.glob("*/*.jsonl"))
            return True
        except StopIteration:
            return False

    def iter_entries(self, conn: sqlite3.Connection) -> Iterator[IngestEntry]:
        if not self.projects_dir.exists():
            raise FileNotFoundError(
                f"Projects directory not found: {self.projects_dir}. "
                "Is Claude Code installed?"
            )

        _ensure_metadata_table(conn)
        desktop_meta = _load_desktop_metadata(self.desktop_sessions_dir)
        seen_session_ids: set[str] = set()

        # ``projects_dir/<encoded-cwd>/<sessionId>.jsonl`` only — skip nested
        # ``subagents/agent-*.jsonl`` transcripts which belong to a separate
        # opt-in ingest path (``ingest_subagent_logs``).
        for session_path in sorted(self.projects_dir.glob("*/*.jsonl")):
            try:
                stat = session_path.stat()
            except OSError:
                continue
            mtime = stat.st_mtime
            size = stat.st_size

            byte_offset, last_mtime = _get_cursor(conn, session_path)

            # If the file shrank or rotated, restart from the top.
            if size < byte_offset:
                log.info(
                    "Session file shrank (%s: %d -> %d), resetting cursor",
                    session_path.name,
                    byte_offset,
                    size,
                )
                byte_offset = 0

            if byte_offset >= size and mtime == last_mtime:
                continue  # already fully consumed and untouched

            session_id = session_path.stem  # filename minus .jsonl
            project_name = _project_name_from_dir(session_path.parent.name)

            # Count existing user-prompt lines that come before our cursor so
            # turn_index stays accurate across resumed ingests.
            turn_index = self._count_prior_user_prompts(session_path, byte_offset)

            new_offset = byte_offset
            try:
                with open(session_path, "rb") as f:
                    f.seek(byte_offset)
                    for raw in f:
                        line_bytes = len(raw)
                        new_offset += line_bytes
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        try:
                            d = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        if not _counts_as_session_turn(d):
                            continue

                        # Every session-parser turn advances the index, but
                        # only real prompts are ingested.
                        if _is_user_prompt_line(d):
                            yield IngestEntry(
                                content=d["message"]["content"].strip(),
                                entry_type="raw",
                                source_model="claude",
                                source_project=project_name,
                                session_id=session_id,
                                confidence=1.0,
                                turn_index=turn_index,
                            )
                        turn_index += 1
            except OSError as e:
                log.warning("Failed reading %s: %s", session_path, e)
                continue

            _set_cursor(conn, session_path, new_offset, mtime)

            # Only attach metadata once per session.
            if session_id not in seen_session_ids:
                seen_session_ids.add(session_id)
                meta = desktop_meta.get(session_id)
                if meta:
                    _upsert_session_metadata(conn, session_id, meta)

        conn.commit()

    @staticmethod
    def _count_prior_user_prompts(session_path: Path, byte_offset: int) -> int:
        """Count session-parser user turns before ``byte_offset`` to seed turn_index."""
        if byte_offset <= 0:
            return 0
        count = 0
        try:
            with open(session_path, "rb") as f:
                consumed = 0
                for raw in f:
                    if consumed >= byte_offset:
                        break
                    consumed += len(raw)
                    try:
                        d = json.loads(raw.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        continue
                    if _counts_as_session_turn(d):
                        count += 1
        except OSError:
            return 0
        return count

    @property
    def metadata(self) -> dict:
        return {
            "projects_dir": str(self.projects_dir),
            "desktop_sessions_dir": (
                str(self.desktop_sessions_dir) if self.desktop_sessions_dir else None
            ),
        }


# ---------------------------------------------------------------------------
# Legacy provider — reads ~/.claude/history.jsonl
# ---------------------------------------------------------------------------

# Cache for session turn lookups within a single legacy-ingest run
_session_turn_cache: dict[str, list] = {}


def _load_state(state_path: Path) -> dict:
    try:
        return json.loads(state_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {"last_line": 0, "last_session_id": None, "file_size": 0}


def _save_state(state_path: Path, state: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state))


def _resolve_turn_index(session_id: str, content: str, projects_dir: Path) -> int | None:
    """Match a history.jsonl entry back to a turn in its session JSONL."""
    if session_id in _session_turn_cache:
        turns = _session_turn_cache[session_id]
    else:
        from cortex.sessions import find_session_file, read_session_turns

        session_path = find_session_file(session_id, projects_dir)
        if session_path is None:
            _session_turn_cache[session_id] = []
            return None
        turns = read_session_turns(session_path)
        _session_turn_cache[session_id] = turns

    content_stripped = content.strip()
    for turn in turns:
        if turn.user_text == content_stripped:
            return turn.index
        if len(content_stripped) > 50 and turn.user_text.startswith(content_stripped[:50]):
            return turn.index
    return None


class ClaudeHistoryProvider:
    """Legacy ingestion provider for ``~/.claude/history.jsonl``.

    Modern Claude Code stopped writing to history.jsonl, so this is kept only
    as a fallback for older installs and for tests. ``ClaudeProjectsProvider``
    is the registered default.
    """

    name = "claude-history"

    def __init__(
        self,
        history_path: Path = None,
        state_path: Path = None,
        projects_dir: Path = None,
    ):
        self.history_path = Path(history_path) if history_path else HISTORY_PATH
        self.state_path = Path(state_path) if state_path else STATE_PATH
        self.projects_dir = projects_dir if projects_dir is not None else PROJECTS_DIR

    def detect(self) -> bool:
        return self.history_path.exists()

    def iter_entries(self, conn: sqlite3.Connection) -> Iterator[IngestEntry]:
        if not self.history_path.exists():
            raise FileNotFoundError(
                f"History file not found: {self.history_path}. "
                "Is Claude Code installed? Expected at ~/.claude/history.jsonl"
            )

        state = _load_state(self.state_path)
        file_size = self.history_path.stat().st_size

        if file_size < state.get("file_size", 0):
            log.info("History file shrank (%d -> %d), resetting cursor", state["file_size"], file_size)
            state["last_line"] = 0

        last_line = state["last_line"]

        with open(self.history_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f):
                if line_no < last_line:
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    log.warning("Malformed JSON at line %d, skipping", line_no)
                    continue

                content = entry.get("display", "")
                if not content or len(content) < MIN_CONTENT_LEN:
                    continue

                session_id = entry.get("sessionId")
                turn_index = None
                if self.projects_dir and session_id:
                    turn_index = _resolve_turn_index(session_id, content, self.projects_dir)

                state["last_session_id"] = session_id
                last_line = line_no + 1

                yield IngestEntry(
                    content=content,
                    entry_type="raw",
                    source_model="claude",
                    source_project=entry.get("project"),
                    session_id=session_id,
                    confidence=1.0,
                    turn_index=turn_index,
                )

        state["last_line"] = last_line
        state["file_size"] = file_size
        _save_state(self.state_path, state)

    @property
    def metadata(self) -> dict:
        return {
            "history_path": str(self.history_path),
            "state_path": str(self.state_path),
            "projects_dir": str(self.projects_dir),
        }


# Default registration: projects-based provider takes the "claude" name.
register("claude", ClaudeProjectsProvider)
register("claude-history", ClaudeHistoryProvider)

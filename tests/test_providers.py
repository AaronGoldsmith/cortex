"""Tests for ingestion providers — Claude extraction and Goose provider."""

import json
import sqlite3

import pytest

from cortex.db import init_db, get_connection
from cortex.ingest import run_provider_ingest
from cortex.providers.claude import ClaudeHistoryProvider, ClaudeProjectsProvider
from cortex.providers.goose import GooseProvider


@pytest.fixture
def db(tmp_path):
    """Fresh Cortex database for each test."""
    db_path = tmp_path / "cortex.db"
    init_db(db_path)
    conn = get_connection(db_path)
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# Claude provider tests
# ---------------------------------------------------------------------------


def test_claude_provider_iter_entries(db, tmp_path):
    """ClaudeHistoryProvider yields entries and the orchestrator ingests them."""
    history_path = tmp_path / "history.jsonl"
    state_path = tmp_path / "state.json"

    lines = []
    for i in range(3):
        lines.append(json.dumps({
            "display": f"This is test entry number {i} with enough content to pass filter",
            "sessionId": f"session-{i}",
            "project": "test-project",
        }))
    history_path.write_text("\n".join(lines) + "\n")

    provider = ClaudeHistoryProvider(history_path, state_path, projects_dir=None)
    stats = run_provider_ingest(db, provider)

    assert stats["ingested"] == 3
    assert stats["skipped"] == 0
    assert stats["errors"] == 0

    rows = db.execute("SELECT source_model, source_project FROM entries").fetchall()
    assert all(r[0] == "claude" for r in rows)
    assert all(r[1] == "test-project" for r in rows)


def test_claude_provider_cursor_state(db, tmp_path):
    """Second ingest adds nothing thanks to cursor state."""
    history_path = tmp_path / "history.jsonl"
    state_path = tmp_path / "state.json"

    lines = [json.dumps({
        "display": f"Entry {i} with sufficient content for ingestion",
        "sessionId": f"s-{i}",
        "project": "proj",
    }) for i in range(3)]
    history_path.write_text("\n".join(lines) + "\n")

    provider = ClaudeHistoryProvider(history_path, state_path, projects_dir=None)
    stats1 = run_provider_ingest(db, provider)
    assert stats1["ingested"] == 3

    provider2 = ClaudeHistoryProvider(history_path, state_path, projects_dir=None)
    stats2 = run_provider_ingest(db, provider2)
    assert stats2["ingested"] == 0


def test_claude_provider_detect(tmp_path):
    """detect() returns True only when history file exists."""
    provider = ClaudeHistoryProvider(
        history_path=tmp_path / "nonexistent.jsonl",
        state_path=tmp_path / "state.json",
    )
    assert provider.detect() is False

    (tmp_path / "history.jsonl").write_text("")
    provider2 = ClaudeHistoryProvider(
        history_path=tmp_path / "history.jsonl",
        state_path=tmp_path / "state.json",
    )
    assert provider2.detect() is True


# ---------------------------------------------------------------------------
# Goose provider tests
# ---------------------------------------------------------------------------


def _create_goose_db(path):
    """Create a minimal Goose-schema SQLite database for testing."""
    conn = sqlite3.connect(str(path))
    conn.executescript("""
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL DEFAULT '',
            working_dir TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            provider_name TEXT
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            message_id TEXT,
            session_id TEXT NOT NULL REFERENCES sessions(id),
            role TEXT NOT NULL,
            content_json TEXT NOT NULL,
            created_timestamp INTEGER NOT NULL
        );
    """)
    return conn


def test_goose_provider_iter_entries(db, tmp_path):
    """GooseProvider reads messages from a Goose sessions.db and ingests them."""
    goose_db_path = tmp_path / "sessions.db"
    goose_conn = _create_goose_db(goose_db_path)

    goose_conn.execute(
        "INSERT INTO sessions (id, name, working_dir, provider_name) VALUES (?, ?, ?, ?)",
        ("session-1", "test", "/home/user/myproject", "openrouter"),
    )
    for i in range(5):
        content = json.dumps([{"type": "text", "text": f"Goose message number {i} with enough content to pass"}])
        goose_conn.execute(
            "INSERT INTO messages (message_id, session_id, role, content_json, created_timestamp) "
            "VALUES (?, ?, ?, ?, ?)",
            (f"msg-{i}", "session-1", "user" if i % 2 == 0 else "assistant", content, 1000 + i),
        )
    goose_conn.commit()
    goose_conn.close()

    provider = GooseProvider(db_path=goose_db_path)
    stats = run_provider_ingest(db, provider)

    assert stats["ingested"] == 5
    assert stats["errors"] == 0

    rows = db.execute("SELECT source_model, source_project, session_id FROM entries").fetchall()
    assert all("goose" in r[0] for r in rows)
    assert all(r[1] == "myproject" for r in rows)
    assert all(r[2] == "session-1" for r in rows)


def test_goose_provider_cursor_state(db, tmp_path):
    """Second Goose ingest only picks up new messages."""
    goose_db_path = tmp_path / "sessions.db"
    goose_conn = _create_goose_db(goose_db_path)

    goose_conn.execute(
        "INSERT INTO sessions (id, name, working_dir, provider_name) VALUES (?, ?, ?, ?)",
        ("s1", "test", "/home/user/proj", "chatgpt_codex"),
    )
    for i in range(3):
        content = json.dumps([{"type": "text", "text": f"First batch message {i} with enough content here"}])
        goose_conn.execute(
            "INSERT INTO messages (message_id, session_id, role, content_json, created_timestamp) "
            "VALUES (?, ?, ?, ?, ?)",
            (f"msg-{i}", "s1", "user", content, 1000 + i),
        )
    goose_conn.commit()

    provider = GooseProvider(db_path=goose_db_path)
    stats1 = run_provider_ingest(db, provider)
    assert stats1["ingested"] == 3

    # Add more messages
    for i in range(3, 6):
        content = json.dumps([{"type": "text", "text": f"Second batch message {i} with enough content here"}])
        goose_conn.execute(
            "INSERT INTO messages (message_id, session_id, role, content_json, created_timestamp) "
            "VALUES (?, ?, ?, ?, ?)",
            (f"msg-{i}", "s1", "user", content, 2000 + i),
        )
    goose_conn.commit()
    goose_conn.close()

    provider2 = GooseProvider(db_path=goose_db_path)
    stats2 = run_provider_ingest(db, provider2)
    assert stats2["ingested"] == 3

    total = db.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
    assert total == 6


def test_goose_provider_detect(tmp_path):
    """detect() returns True only when Goose DB exists."""
    provider = GooseProvider(db_path=tmp_path / "nonexistent.db")
    assert provider.detect() is False

    goose_db_path = tmp_path / "sessions.db"
    _create_goose_db(goose_db_path).close()
    provider2 = GooseProvider(db_path=goose_db_path)
    assert provider2.detect() is True


def test_goose_provider_skips_short_content(db, tmp_path):
    """Messages with content shorter than 10 chars are skipped."""
    goose_db_path = tmp_path / "sessions.db"
    goose_conn = _create_goose_db(goose_db_path)

    goose_conn.execute(
        "INSERT INTO sessions (id, name, working_dir, provider_name) VALUES (?, ?, ?, ?)",
        ("s1", "test", "/tmp", "test_provider"),
    )
    # Short message
    goose_conn.execute(
        "INSERT INTO messages (message_id, session_id, role, content_json, created_timestamp) "
        "VALUES (?, ?, ?, ?, ?)",
        ("msg-short", "s1", "user", json.dumps([{"type": "text", "text": "hi"}]), 1000),
    )
    # Long enough message
    goose_conn.execute(
        "INSERT INTO messages (message_id, session_id, role, content_json, created_timestamp) "
        "VALUES (?, ?, ?, ?, ?)",
        ("msg-long", "s1", "user", json.dumps([{"type": "text", "text": "This is a long enough message to be ingested"}]), 1001),
    )
    goose_conn.commit()
    goose_conn.close()

    provider = GooseProvider(db_path=goose_db_path)
    stats = run_provider_ingest(db, provider)

    assert stats["ingested"] == 1


def test_goose_provider_source_model_includes_provider(db, tmp_path):
    """source_model includes the Goose provider name (e.g. goose/chatgpt_codex)."""
    goose_db_path = tmp_path / "sessions.db"
    goose_conn = _create_goose_db(goose_db_path)

    goose_conn.execute(
        "INSERT INTO sessions (id, name, working_dir, provider_name) VALUES (?, ?, ?, ?)",
        ("s1", "test", "/tmp/myproject", "chatgpt_codex"),
    )
    goose_conn.execute(
        "INSERT INTO messages (message_id, session_id, role, content_json, created_timestamp) "
        "VALUES (?, ?, ?, ?, ?)",
        ("msg-1", "s1", "user",
         json.dumps([{"type": "text", "text": "A sufficiently long message for the test"}]),
         1000),
    )
    goose_conn.commit()
    goose_conn.close()

    provider = GooseProvider(db_path=goose_db_path)
    run_provider_ingest(db, provider)

    row = db.execute("SELECT source_model FROM entries").fetchone()
    assert row[0] == "goose/chatgpt_codex"


# ---------------------------------------------------------------------------
# ClaudeProjectsProvider tests — projects/<encoded-cwd>/<sessionId>.jsonl
# ---------------------------------------------------------------------------


def _write_session_jsonl(path, lines):
    """Write a list of dicts as a JSONL session file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(l) for l in lines) + "\n",
        encoding="utf-8",
    )


def _user_line(text):
    """A user-prompt JSONL row in the projects/ format."""
    return {"type": "user", "message": {"role": "user", "content": text}}


def _assistant_line(text):
    return {
        "type": "assistant",
        "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
    }


def _tool_result_line():
    """User-typed row whose content is a list (a tool_result, must be skipped)."""
    return {
        "type": "user",
        "message": {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]},
    }


def test_projects_provider_extracts_user_prompts(db, tmp_path):
    """Walks projects_dir/*/<sid>.jsonl and yields one entry per user prompt."""
    projects = tmp_path / "projects"
    session = projects / "C--Users-test-Development-foo" / "sess-1.jsonl"
    _write_session_jsonl(session, [
        _user_line("First real prompt with enough content to ingest"),
        _assistant_line("response one"),
        _tool_result_line(),  # must be skipped
        _user_line("Second real prompt also long enough to ingest"),
        _assistant_line("response two"),
    ])

    provider = ClaudeProjectsProvider(projects_dir=projects, desktop_sessions_dir=None)
    stats = run_provider_ingest(db, provider)

    assert stats["ingested"] == 2
    assert stats["errors"] == 0
    rows = db.execute(
        "SELECT content, source_model, source_project, session_id, turn_index "
        "FROM entries ORDER BY turn_index"
    ).fetchall()
    assert [r[4] for r in rows] == [0, 1]
    assert all(r[1] == "claude" for r in rows)
    assert all(r[2] == "foo" for r in rows)
    assert all(r[3] == "sess-1" for r in rows)


def test_projects_provider_per_file_cursor_is_incremental(db, tmp_path):
    """Re-running picks up only new lines appended after the cursor."""
    projects = tmp_path / "projects"
    session = projects / "C--proj" / "s.jsonl"
    _write_session_jsonl(session, [
        _user_line("Initial prompt one is long enough to count"),
        _user_line("Initial prompt two is long enough to count"),
    ])

    provider = ClaudeProjectsProvider(projects_dir=projects, desktop_sessions_dir=None)
    stats1 = run_provider_ingest(db, provider)
    assert stats1["ingested"] == 2

    # Append more lines to the same session file.
    with open(session, "a", encoding="utf-8") as f:
        f.write(json.dumps(_user_line("Third prompt added later, also long enough")) + "\n")

    provider2 = ClaudeProjectsProvider(projects_dir=projects, desktop_sessions_dir=None)
    stats2 = run_provider_ingest(db, provider2)
    assert stats2["ingested"] == 1

    # turn_index must continue from the prior cursor position.
    rows = db.execute(
        "SELECT turn_index FROM entries WHERE session_id = 's' ORDER BY turn_index"
    ).fetchall()
    assert [r[0] for r in rows] == [0, 1, 2]


def test_projects_provider_skips_short_and_system_lines(db, tmp_path):
    """Short content, command-message tags, and tool_result rows are filtered."""
    projects = tmp_path / "projects"
    session = projects / "C--p" / "s.jsonl"
    _write_session_jsonl(session, [
        _user_line("hi"),  # too short
        _user_line("<command-name>do-thing</command-name>"),  # CLI-injected
        _user_line("Caveat: The messages below were generated by the user"),  # system preamble
        _tool_result_line(),
        _user_line("This is a real prompt long enough to ingest"),
    ])

    provider = ClaudeProjectsProvider(projects_dir=projects, desktop_sessions_dir=None)
    stats = run_provider_ingest(db, provider)
    assert stats["ingested"] == 1


def test_projects_provider_detect(tmp_path):
    """detect() requires a projects dir with at least one .jsonl file."""
    projects = tmp_path / "projects"
    provider = ClaudeProjectsProvider(projects_dir=projects, desktop_sessions_dir=None)
    assert provider.detect() is False

    projects.mkdir()
    assert provider.detect() is False

    (projects / "sub").mkdir()
    (projects / "sub" / "x.jsonl").write_text("")
    assert provider.detect() is True


def test_projects_provider_metadata_enrichment(db, tmp_path):
    """Desktop-app metadata files populate claude_session_metadata."""
    projects = tmp_path / "projects"
    session_id = "abc-123"
    session_file = projects / "C--proj" / f"{session_id}.jsonl"
    _write_session_jsonl(session_file, [
        _user_line("Real prompt long enough to be ingested"),
    ])

    desktop = tmp_path / "desktop-sessions" / "userId" / "workspaceId"
    desktop.mkdir(parents=True)
    (desktop / "local_xyz.json").write_text(json.dumps({
        "sessionId": "local_xyz",
        "cliSessionId": session_id,
        "title": "Test conversation title",
        "model": "claude-opus-4-7",
        "permissionMode": "auto",
        "scheduledTaskId": None,
        "sessionType": "interactive",
        "processName": "test-process",
    }), encoding="utf-8")

    provider = ClaudeProjectsProvider(
        projects_dir=projects,
        desktop_sessions_dir=tmp_path / "desktop-sessions",
    )
    stats = run_provider_ingest(db, provider)
    assert stats["ingested"] == 1

    meta = db.execute(
        "SELECT title, model, permission_mode, source FROM claude_session_metadata "
        "WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    assert meta is not None
    assert meta[0] == "Test conversation title"
    assert meta[1] == "claude-opus-4-7"
    assert meta[2] == "auto"
    assert meta[3] == "desktop_app"


def test_projects_provider_handles_file_rotation(db, tmp_path):
    """If a session file shrinks below the cursor, restart from the top."""
    projects = tmp_path / "projects"
    session = projects / "C--p" / "s.jsonl"
    _write_session_jsonl(session, [
        _user_line("First version, long enough to ingest"),
        _user_line("Second version, long enough to ingest"),
    ])

    provider = ClaudeProjectsProvider(projects_dir=projects, desktop_sessions_dir=None)
    run_provider_ingest(db, provider)

    # File "rotates" — replaced with smaller content. Bump mtime so the
    # provider re-reads it (filesystems with second-resolution mtimes can
    # otherwise see no change between back-to-back writes).
    import os, time
    _write_session_jsonl(session, [
        _user_line("Replacement prompt, still long enough to ingest"),
    ])
    future = time.time() + 5
    os.utime(session, (future, future))

    provider2 = ClaudeProjectsProvider(projects_dir=projects, desktop_sessions_dir=None)
    stats = run_provider_ingest(db, provider2)
    assert stats["ingested"] == 1

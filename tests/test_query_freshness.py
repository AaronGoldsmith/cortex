"""Tests for query freshness, project filtering, and embedding backend.

Covers the recency blind spot: undistilled entries (knowledge the distiller
hasn't processed yet) must be reachable from a default query, and the
--project filter must actually filter distillations, not silently no-op.
"""

import pytest

from cortex.db import (
    get_connection,
    init_db,
    insert_distillation,
    insert_entry,
    mark_entries_distilled,
)
from cortex.embedder import backend_name, embed
from cortex.query import query, staleness


@pytest.fixture
def db(tmp_path):
    """Fresh Cortex database in a temp directory."""
    db_path = str(tmp_path / "test.db")
    init_db(db_path)
    conn = get_connection(db_path)
    yield conn
    conn.close()


def test_fresh_undistilled_entries_surface_by_default(db):
    """Knowledge ingested after the last distill run must be queryable
    without any flag — this is the recency blind spot regression test."""
    text = "The Godot debugger UI opens from the Debugger tab in the bottom panel."
    insert_entry(db, content=text, entry_type="raw", embedding=embed(text))

    results = query(db, "how do I open the godot debugger", top_k=5)
    assert any(r["kind"] == "entry" and "Godot" in r["content"] for r in results), (
        "Undistilled entry should surface in a default query"
    )


def test_distilled_entries_drop_out_of_default_results(db):
    """Once an entry is distilled, the distillation represents it — the raw
    entry should only come back with include_raw=True."""
    text = "Use EXPLAIN ANALYZE to identify slow query plans in PostgreSQL."
    eid = insert_entry(db, content=text, entry_type="raw", embedding=embed(text))
    summary = "PostgreSQL performance debugging relies on EXPLAIN ANALYZE to find slow plans."
    insert_distillation(
        db,
        content=summary,
        pattern_type="workflow",
        embedding=embed(summary),
        source_entry_ids=[eid],
    )
    mark_entries_distilled(db, [eid])

    default_results = query(db, "postgres slow query debugging", top_k=5)
    kinds = {r["kind"] for r in default_results}
    assert "distillation" in kinds, "Distillation should surface by default"
    assert all(r["kind"] != "entry" for r in default_results), (
        "Distilled raw entries should not surface by default"
    )

    raw_results = query(db, "postgres slow query debugging", top_k=5, include_raw=True)
    assert any(r["kind"] == "entry" for r in raw_results), (
        "include_raw=True should surface distilled raw entries"
    )


def test_project_filter_applies_to_distillations(db):
    """--project must filter distillations via lineage, not silently no-op."""
    text = "React useEffect cleanup functions run before the next effect."
    eid = insert_entry(
        db,
        content=text,
        entry_type="raw",
        source_project="my-react-app",
        embedding=embed(text),
    )
    summary = "React effect cleanup ordering: cleanup runs before the next effect fires."
    insert_distillation(
        db,
        content=summary,
        pattern_type="insight",
        embedding=embed(summary),
        source_entry_ids=[eid],
    )
    mark_entries_distilled(db, [eid])

    matching = query(db, "react useEffect cleanup", top_k=5, project_filter="my-react-app")
    assert any(r["kind"] == "distillation" for r in matching), (
        "Distillation should match its source entry's project"
    )

    bogus = query(db, "react useEffect cleanup", top_k=5, project_filter="no-such-project")
    assert bogus == [], "A bogus project filter must return nothing, not unfiltered results"


def test_project_filter_applies_to_fresh_entries(db):
    """The fresh window respects the project filter too."""
    text = "Vite dev server proxies API requests via server.proxy config."
    insert_entry(
        db,
        content=text,
        entry_type="raw",
        source_project="vite-app",
        embedding=embed(text),
    )

    assert query(db, "vite proxy config", top_k=5, project_filter="vite-app"), (
        "Fresh entry should match its own project"
    )
    assert query(db, "vite proxy config", top_k=5, project_filter="other-project") == []


def test_staleness_reports_undistilled_backlog(db):
    text = "Some fresh knowledge that has not been distilled."
    insert_entry(db, content=text, entry_type="raw", embedding=embed(text))

    undistilled, last_distill = staleness(db)
    assert undistilled == 1
    assert last_distill is None


def test_fast_embedding_backend_selected():
    """fastembed (ONNX) should be the active backend when installed —
    it cuts query startup from ~19s (torch import) to ~2.6s."""
    pytest.importorskip("fastembed")
    assert backend_name() == "fastembed"

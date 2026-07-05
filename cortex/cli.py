"""Cortex CLI — knowledge ledger commands."""

import json
import os
import subprocess
import sys

import click

from cortex.config import (
    CORTEX_DIR,
    DB_PATH,
    DEFAULT_TOP_K,
    ENTRY_TYPES,
    HISTORY_PATH,
    STATE_PATH,
)


@click.group()
def main():
    """Cortex — persistent, model-agnostic knowledge ledger."""
    # Stored knowledge can contain Unicode that redirected Windows streams
    # using a legacy code page cannot encode. Keep output readable instead of
    # crashing after the command has completed its work.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(errors="replace")


@main.command()
def init():
    """Initialize Cortex: create ~/.cortex/ and set up the database."""
    from cortex.db import init_db

    CORTEX_DIR.mkdir(parents=True, exist_ok=True)
    init_db(DB_PATH)
    click.echo(f"Cortex initialized at {CORTEX_DIR}")
    click.echo(f"Database: {DB_PATH}")


@main.command("write")
@click.argument("content")
@click.option("--type", "entry_type", default="observation", type=click.Choice(sorted(ENTRY_TYPES)))
@click.option("--model", "source_model", default=None, help="Source model name")
@click.option("--project", "source_project", default=None, help="Source project path")
@click.option("--confidence", default=1.0, type=float, help="Confidence score 0.0-1.0")
def write_entry(content, entry_type, source_model, source_project, confidence):
    """Write an entry to the knowledge ledger."""
    from cortex.db import get_connection, insert_entry
    from cortex.embedder import embed

    _ensure_initialized()
    conn = get_connection(DB_PATH)
    embedding = embed(content)
    entry_id = insert_entry(
        conn,
        content=content,
        entry_type=entry_type,
        source_model=source_model,
        source_project=source_project,
        session_id=None,
        confidence=confidence,
        embedding=embedding,
    )
    if entry_id:
        click.echo(f"Entry {entry_id} written.")
    else:
        click.echo("Duplicate entry, skipped.")
    conn.close()


@main.command()
@click.argument("text")
@click.option("-k", "--top-k", default=DEFAULT_TOP_K, help="Number of results")
@click.option("--project", default=None, help="Filter by project path")
@click.option("--include-raw", is_flag=True,
              help="Also search raw entries that have already been distilled")
def query(text, top_k, project, include_raw):
    """Search the knowledge ledger."""
    from cortex.db import get_connection
    from cortex.query import format_results, staleness
    from cortex.query import query as do_query

    _ensure_initialized()
    conn = get_connection(DB_PATH)
    results = do_query(
        conn, text, top_k=top_k, project_filter=project, include_raw=include_raw
    )
    click.echo(format_results(results))
    undistilled, last_distill = staleness(conn)
    if undistilled > 100:
        click.echo(
            f"Note: {undistilled} entries undistilled (last distill: "
            f"{last_distill or 'never'}). Run 'cortex distill' to refine them.",
            err=True,
        )
    conn.close()


@main.command()
@click.option("--source", type=click.Choice(["claude", "codex", "goose", "all"]), default="claude",
              help="Data source to ingest from (default: claude)")
@click.option("--background", is_flag=True, help="Run in background (for hooks)")
@click.option("--memory", is_flag=True, help="Also ingest .claude/projects/*/memory/*.md files")
@click.option("--subagents", is_flag=True, help="Also ingest subagent conversation logs")
@click.option("--all", "ingest_all", is_flag=True, help="Ingest all sub-sources for the selected provider")
@click.option("--backfill-turns", is_flag=True, help="Populate turn_index on existing entries by matching them to session JSONL files")
def ingest(source, background, memory, subagents, ingest_all, backfill_turns):
    """Ingest AI tool session history into the ledger."""
    if background:
        # Spawn self as background process
        click.echo("cortex: ingesting session...", err=True)
        popen_kwargs = {
            "stdout": open(CORTEX_DIR / "ingest.log", "a"),
            "stderr": subprocess.STDOUT,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.DETACHED_PROCESS
        else:
            popen_kwargs["start_new_session"] = True
        subprocess.Popen(
            [sys.executable, "-m", "cortex.cli", "ingest", "--source", source],
            **popen_kwargs,
        )
        return

    from cortex.config import PROJECTS_DIR
    from cortex.db import get_connection
    from cortex.ingest import backfill_turn_indices, ingest_history, ingest_memory_files, ingest_subagent_logs, run_provider_ingest
    from cortex.providers import discover_providers, get_provider

    _ensure_initialized()
    conn = get_connection(DB_PATH)
    try:
        if backfill_turns:
            bstats = backfill_turn_indices(conn, PROJECTS_DIR)
            click.echo(
                f"Backfill -- Updated: {bstats['updated']}, "
                f"Skipped: {bstats['skipped']}"
            )
            return

        # Warn if Claude-specific flags used with non-Claude source
        if source not in ("claude", "all") and (memory or subagents):
            click.echo(f"Warning: --memory/--subagents only apply to Claude source, ignoring", err=True)

        # Determine which providers to run
        if source == "all":
            sources = discover_providers()
            if not sources:
                click.echo("No providers detected on this machine.", err=True)
                sys.exit(1)
        else:
            sources = [source]

        for src in sources:
            if src == "claude":
                # Claude uses the facade for backward compat (state file, turn resolution)
                stats = ingest_history(conn, HISTORY_PATH, STATE_PATH, projects_dir=PROJECTS_DIR)
                click.echo(
                    f"Claude  -- Ingested: {stats['ingested']}, "
                    f"Skipped: {stats['skipped']}, "
                    f"Errors: {stats['errors']}"
                )

                if memory or ingest_all:
                    mstats = ingest_memory_files(conn, PROJECTS_DIR)
                    click.echo(
                        f"Memory  -- Ingested: {mstats['ingested']}, "
                        f"Skipped: {mstats['skipped']}, "
                        f"Errors: {mstats['errors']}"
                    )

                if subagents or ingest_all:
                    sstats = ingest_subagent_logs(conn, PROJECTS_DIR)
                    click.echo(
                        f"Agents  -- Ingested: {sstats['ingested']}, "
                        f"Skipped: {sstats['skipped']}, "
                        f"Errors: {sstats['errors']}"
                    )
            else:
                provider = get_provider(src)
                if not provider.detect():
                    click.echo(f"{src.title()} -- not detected, skipping")
                    continue
                stats = run_provider_ingest(conn, provider)
                label = src.title().ljust(7)
                click.echo(
                    f"{label}-- Ingested: {stats['ingested']}, "
                    f"Skipped: {stats['skipped']}, "
                    f"Errors: {stats['errors']}"
                )

    except FileNotFoundError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    finally:
        conn.close()


@main.command()
@click.option("--max-batches", default=10, help="Maximum number of batches to process (limits LLM cost)")
@click.option("--batch-size", default=10, help="Entries per batch")
@click.option("--dry-run", is_flag=True, help="Show what would be distilled without making LLM calls")
@click.option("--context-window", default=3, type=int, help="Include N surrounding turns from the session as LLM context (0=off, max 20)")
def distill(max_batches, batch_size, dry_run, context_window):
    """Extract patterns from raw entries using an LLM.

    Reads undistilled entries in batches, sanitizes secrets, sends them to an
    LLM to identify recurring patterns and insights, then writes the results
    back as distillations with lineage to source entries. Each batch = 1 LLM
    API call. Use --dry-run to preview before spending tokens. Use
    --context-window N to include N surrounding conversation turns from the
    original session, giving the distiller richer dialogue context.
    """
    from cortex.db import get_connection
    from cortex.distill import distill as do_distill

    _ensure_initialized()
    conn = get_connection(DB_PATH)
    stats = do_distill(conn, max_batches=max_batches, batch_size=batch_size, dry_run=dry_run, context_window=context_window)

    if dry_run:
        click.echo(f"DRY RUN — {stats['batches']} batches, {stats['entries_processed']} entries")
        click.echo(f"Estimated LLM calls: {stats['batches']}")
        click.echo()
        for batch_info in stats.get("plan", []):
            click.echo(f"  Batch {batch_info['batch']}: {batch_info['entry_count']} entries "
                       f"(IDs: {batch_info['entry_ids'][:5]}{'...' if len(batch_info['entry_ids']) > 5 else ''})")
            if batch_info["has_secrets_redacted"]:
                click.echo(f"    ! Contains secrets that will be redacted")
            for preview in batch_info["preview"]:
                click.echo(f"    - {preview}")
            click.echo()
    else:
        skipped = stats.get('skipped', 0)
        click.echo(
            f"Batches: {stats['batches']}, "
            f"Distillations: {stats['distillations']}, "
            f"Entries processed: {stats['entries_processed']}, "
            f"Skipped (insufficient context): {skipped}, "
            f"Errors: {stats['errors']}"
        )
    conn.close()


@main.command()
@click.argument("distillation_id", type=int)
@click.option("--window", default=5, type=int, help="Number of conversation turns to show before and after each source entry")
def trace(distillation_id, window):
    """Trace a distillation back to its source entries and conversation.

    Given a distillation ID, shows its content, the source entries that
    produced it (via lineage), and the surrounding conversation turns from
    the original session JSONL files so you can see the full context.
    """
    from cortex.config import PROJECTS_DIR
    from cortex.db import get_connection
    from cortex.sessions import find_session_file, format_turn, get_turn_context, read_session_turns

    _ensure_initialized()
    conn = get_connection(DB_PATH)

    # Fetch the distillation
    dist = conn.execute(
        "SELECT id, content, pattern_type, confidence, context_window, created_at "
        "FROM distillations WHERE id = ?",
        (distillation_id,),
    ).fetchone()
    if not dist:
        click.echo(f"Distillation {distillation_id} not found.")
        conn.close()
        return

    click.echo(f"Distillation D{dist[0]}")
    click.echo(f"  Pattern:    {dist[1]}")
    click.echo(f"  Type:       {dist[2]}")
    click.echo(f"  Confidence: {dist[3]}")
    click.echo(f"  Context window used: {dist[4] or 0}")
    click.echo(f"  Created:    {dist[5]}")
    click.echo()

    # Fetch source entries via lineage
    rows = conn.execute(
        "SELECT e.id, e.content, e.session_id, e.turn_index, e.source_project, e.created_at "
        "FROM lineage l JOIN entries e ON l.entry_id = e.id "
        "WHERE l.distillation_id = ? ORDER BY e.created_at",
        (distillation_id,),
    ).fetchall()

    if not rows:
        click.echo("  No source entries found in lineage.")
        conn.close()
        return

    def _safe_echo(text):
        """Echo text, replacing unencodable chars for Windows terminals."""
        try:
            click.echo(text)
        except UnicodeEncodeError:
            click.echo(text.encode("ascii", errors="replace").decode("ascii"))

    _safe_echo(f"Source entries ({len(rows)}):")
    for row in rows:
        eid, content, session_id, turn_index, project, created = row[0], row[1], row[2], row[3], row[4], row[5]
        _safe_echo(f"\n  Entry E{eid} (project: {project}, date: {created})")
        content_preview = content[:150] + "..." if len(content) > 150 else content
        _safe_echo(f"    Content: {content_preview}")

        if session_id and turn_index is not None:
            session_path = find_session_file(session_id, PROJECTS_DIR)
            if session_path:
                context_turns = get_turn_context(session_path, turn_index, window)
                if context_turns:
                    _safe_echo(f"    Conversation (turn {turn_index} +-{window}):")
                    for turn in context_turns:
                        marker = ">>>" if turn.index == turn_index else "   "
                        user_text = turn.user_text[:120] + "..." if len(turn.user_text) > 120 else turn.user_text
                        _safe_echo(f"      {marker} [{turn.index}] USER: {user_text}")
                        if turn.assistant_text:
                            asst = turn.assistant_text[:200] + "..." if len(turn.assistant_text) > 200 else turn.assistant_text
                            _safe_echo(f"      {marker}      ASSISTANT: {asst}")
                else:
                    click.echo(f"    (no conversation context available)")
            else:
                click.echo(f"    Session file not found for {session_id}")
        else:
            click.echo(f"    (no turn_index — run 'cortex ingest --backfill-turns' to resolve)")

    conn.close()


@main.command("eval")
@click.option("--generate", is_flag=True, help="Auto-generate retrieval eval cases from existing entries")
@click.option("--seed-qa", is_flag=True, help="Generate Q&A eval cases from curated memory entries")
@click.option("--top-k", default=5, help="Results per query to evaluate")
@click.option("--history", is_flag=True, help="Show eval trend over time")
@click.option("--backfill-variants", is_flag=True, help="Add query variants to existing cases that lack them")
@click.option("--compare-context", "compare_context_flag", is_flag=True, help="A/B eval: distillation quality with vs without conversation context")
@click.option("--llm-judge", is_flag=True, help="Score results with LLM judge on relevance/faithfulness (1-5)")
@click.option("--retire", is_flag=True, help="Auto-retire cases that have passed consistently")
@click.option("--adversarial", is_flag=True, help="Generate adversarial eval cases using LLM")
def run_eval(generate, seed_qa, top_k, history, backfill_variants, compare_context_flag, llm_judge, retire, adversarial):
    """Run evaluation suite against current knowledge base."""
    from cortex.config import EVAL_CASE_HISTORY_PATH, EVAL_CASES_RETIRED_PATH
    from cortex.db import get_connection
    from cortex.eval import (
        EVAL_CASES_PATH,
        backfill_variants as do_backfill,
        compare_evals,
        generate_adversarial_cases,
        generate_eval_cases,
        load_case_history,
        load_eval_cases,
        load_eval_history,
        load_retired_cases,
        retire_stale_cases,
        run_eval,
        save_case_history,
        save_eval_cases,
        save_retired_cases,
        seed_qa_cases,
        should_generate_adversarial,
        snapshot_eval,
        update_case_history,
    )

    _ensure_initialized()
    conn = get_connection(DB_PATH)

    if compare_context_flag:
        from cortex.eval import compare_context, format_context_comparison
        result = compare_context(conn, sample_size=20, context_window=2)
        click.echo(format_context_comparison(result))
        conn.close()
        return

    if history:
        h = load_eval_history()
        click.echo(compare_evals(h))
        conn.close()
        return

    if generate or seed_qa:
        cases = load_eval_cases(EVAL_CASES_PATH) if EVAL_CASES_PATH.exists() else []

        if generate:
            new = generate_eval_cases(conn)
            cases.extend(new)
            click.echo(f"Generated {len(new)} retrieval eval cases")

        if seed_qa:
            qa = seed_qa_cases(conn)
            cases.extend(qa)
            click.echo(f"Generated {len(qa)} Q&A eval cases")

        if not cases:
            click.echo("Not enough entries to generate eval cases.")
            conn.close()
            return

        save_eval_cases(EVAL_CASES_PATH, cases)
        click.echo(f"Total: {len(cases)} eval cases → {EVAL_CASES_PATH}")

    cases = load_eval_cases(EVAL_CASES_PATH)
    if not cases:
        click.echo("No eval cases found. Run 'cortex eval --generate' first.")
        conn.close()
        return

    if backfill_variants:
        count = do_backfill(cases)
        save_eval_cases(EVAL_CASES_PATH, cases)
        click.echo(f"Backfilled variants on {count} cases")

    report = run_eval(conn, cases, top_k=top_k, llm_judge=llm_judge)
    click.echo(report.summary())

    # Auto-snapshot for trend tracking
    snapshot_eval(report)
    click.echo(f"(Snapshot saved to eval history)")

    # Auto-update per-case pass/fail history (always runs)
    case_history = load_case_history(EVAL_CASE_HISTORY_PATH)
    update_case_history(case_history, report)
    save_case_history(EVAL_CASE_HISTORY_PATH, case_history)

    # Auto-retire stable cases (opt-in)
    if retire:
        active, retired = retire_stale_cases(cases, case_history)
        if retired:
            # Append to retired cases file
            previously_retired = load_retired_cases(EVAL_CASES_RETIRED_PATH)
            previously_retired.extend(retired)
            save_retired_cases(EVAL_CASES_RETIRED_PATH, previously_retired)

            # Save only active cases
            save_eval_cases(EVAL_CASES_PATH, active)

            click.echo(f"\nRetired {len(retired)} cases (passed 10+ consecutive times):")
            for c in retired:
                click.echo(f"  - {c.description}")
            click.echo(f"Active cases remaining: {len(active)}")
            click.echo(f"Retired cases saved to {EVAL_CASES_RETIRED_PATH}")
        else:
            click.echo("\nNo cases eligible for retirement.")

    # Generate adversarial cases (opt-in)
    if adversarial:
        new_adversarial = generate_adversarial_cases(conn, cases)
        if new_adversarial:
            # Reload cases in case retirement just modified them
            current_cases = load_eval_cases(EVAL_CASES_PATH)
            current_cases.extend(new_adversarial)
            save_eval_cases(EVAL_CASES_PATH, current_cases)

            # Update the marker in case history
            count_row = conn.execute("SELECT COUNT(*) FROM entries").fetchone()
            case_history["_last_adversarial_at_entry_count"] = count_row[0] if count_row else 0
            save_case_history(EVAL_CASE_HISTORY_PATH, case_history)

            click.echo(f"\nGenerated {len(new_adversarial)} adversarial cases:")
            for c in new_adversarial:
                click.echo(f"  - {c.description}")
        else:
            click.echo("\nNo adversarial cases generated (LLM returned no valid cases).")

    conn.close()


@main.command()
@click.option("--diagnose", is_flag=True, help="Analyze failing eval cases and output structured diagnosis")
@click.option("--update-case", type=int, default=None, help="Update eval case by index (0-based)")
@click.option("--query", default=None, help="New query for updated case")
@click.option("--keywords", default=None, help="Comma-separated expected keywords for updated case")
@click.option("--variants", default=None, help="Comma-separated query variants for updated case")
@click.option("--remove-case", type=int, default=None, help="Remove eval case by index (0-based)")
@click.option("--adjust-confidence", nargs=2, type=click.Tuple([str, float]), default=None,
              help="Adjust confidence: ID NEW_CONFIDENCE. Prefix ID with D for "
                   "distillation or E for entry (e.g. D5, E12); bare IDs must be unambiguous.")
def improve(diagnose, update_case, query, keywords, variants, remove_case, adjust_confidence):
    """Tools for the eval-auditor agent to diagnose and fix weak spots."""
    from cortex.db import get_connection
    from cortex.eval import EVAL_CASES_PATH, load_eval_cases, run_eval, save_eval_cases

    _ensure_initialized()

    if diagnose:
        conn = get_connection(DB_PATH)
        cases = load_eval_cases(EVAL_CASES_PATH)
        if not cases:
            click.echo("No eval cases. Run 'cortex eval --generate --seed-qa' first.")
            conn.close()
            return

        report = run_eval(conn, cases, top_k=5)

        # Output structured diagnosis for the agent
        failures = []
        for i, cr in enumerate(report.case_results):
            if not cr.relevance_hit or cr.precision < 0.4:
                failure = {
                    "index": i,
                    "query": cr.case.query,
                    "description": cr.case.description,
                    "case_type": cr.case.case_type,
                    "expected_ids": cr.case.expected_distillation_ids,
                    "anti_ids": cr.case.anti_distillation_ids,
                    "result_ids": cr.result_ids,
                    "relevance_hit": cr.relevance_hit,
                    "precision": cr.precision,
                    "noise": cr.noise,
                    "top_result": cr.top_result_preview,
                }
                # For legacy keyword cases
                if cr.case.expected_keywords:
                    failure["expected_keywords"] = cr.case.expected_keywords
                    failure["answer"] = cr.case.answer
                failures.append(failure)

        click.echo(json.dumps({
            "summary": {
                "total_cases": report.total_cases,
                "avg_relevance": report.avg_relevance,
                "avg_precision": report.avg_precision,
                "avg_noise": report.avg_noise,
                "failing_count": len(failures),
            },
            "failures": failures,
        }, indent=2))
        conn.close()
        return

    if update_case is not None:
        cases = load_eval_cases(EVAL_CASES_PATH)
        if update_case >= len(cases):
            click.echo(f"Case index {update_case} out of range (max {len(cases) - 1})")
            return
        if query:
            cases[update_case].query = query
        if keywords:
            cases[update_case].expected_keywords = [k.strip() for k in keywords.split(",")]
        if variants:
            cases[update_case].query_variants = [v.strip() for v in variants.split(",")]
        save_eval_cases(EVAL_CASES_PATH, cases)
        click.echo(f"Updated case {update_case}: {cases[update_case].description}")
        return

    if remove_case is not None:
        cases = load_eval_cases(EVAL_CASES_PATH)
        if remove_case >= len(cases):
            click.echo(f"Case index {remove_case} out of range (max {len(cases) - 1})")
            return
        removed = cases.pop(remove_case)
        save_eval_cases(EVAL_CASES_PATH, cases)
        click.echo(f"Removed case {remove_case}: {removed.description}")
        return

    if adjust_confidence:
        raw_id, new_conf = adjust_confidence
        prefix = raw_id[0].upper() if raw_id[:1].isalpha() else None
        try:
            item_id = int(raw_id[1:] if prefix else raw_id)
        except ValueError:
            click.echo(f"Invalid ID '{raw_id}' — use a number, optionally prefixed with D or E")
            return
        if prefix not in (None, "D", "E"):
            click.echo(f"Invalid ID prefix '{prefix}' — use D (distillation) or E (entry)")
            return

        conn = get_connection(DB_PATH)
        in_dist = conn.execute(
            "SELECT 1 FROM distillations WHERE id = ?", (item_id,)
        ).fetchone() is not None
        in_entries = conn.execute(
            "SELECT 1 FROM entries WHERE id = ?", (item_id,)
        ).fetchone() is not None

        # Entries and distillations have independent autoincrement IDs, so a
        # bare ID can exist in both tables — require a prefix in that case.
        if prefix is None:
            if in_dist and in_entries:
                click.echo(
                    f"ID {item_id} exists as both a distillation and an entry — "
                    f"disambiguate with D{item_id} or E{item_id}"
                )
                conn.close()
                return
            prefix = "D" if in_dist else "E" if in_entries else None

        if prefix == "D" and in_dist:
            conn.execute(
                "UPDATE distillations SET confidence = ? WHERE id = ?",
                (new_conf, item_id),
            )
            conn.commit()
            click.echo(f"Distillation D{item_id} confidence -> {new_conf}")
        elif prefix == "E" and in_entries:
            conn.execute(
                "UPDATE entries SET confidence = ? WHERE id = ?",
                (new_conf, item_id),
            )
            conn.commit()
            click.echo(f"Entry E{item_id} confidence -> {new_conf}")
        else:
            click.echo(f"No {'distillation' if prefix == 'D' else 'entry' if prefix == 'E' else 'record'} found with ID {item_id}")
        conn.close()
        return

    click.echo("Use --diagnose, --update-case, --remove-case, or --adjust-confidence")


@main.command()
@click.argument("id_str", required=False, default=None)
@click.argument("helpful_str", required=False, default=None)
@click.option("--context", default=None, help="Why this was/wasn't helpful")
@click.option("--stats", is_flag=True, help="Show aggregate feedback statistics")
def feedback(id_str, helpful_str, context, stats):
    """Rate a query result as helpful or not.

    ID is an entry or distillation ID (prefix with 'd' for distillation).
    HELPFUL is 'yes' or 'no'.

    Examples:

        cortex feedback 42 yes --context "Correctly identified the auth pattern"

        cortex feedback d5 no --context "Outdated, we switched to JWT"

        cortex feedback --stats
    """
    from cortex.db import (
        adjust_confidence_from_feedback,
        get_connection,
        get_feedback_stats,
        record_feedback,
    )

    _ensure_initialized()
    conn = get_connection(DB_PATH)

    if stats:
        s = get_feedback_stats(conn)
        click.echo("Feedback Statistics")
        click.echo(f"  Total feedback:  {s['total']}")
        click.echo(f"  Helpful:         {s['helpful_count']} ({s['helpful_rate']}%)")
        click.echo(f"  Not helpful:     {s['unhelpful_count']}")

        if s["top_helpful"]:
            click.echo("\n  Top helpful:")
            for item in s["top_helpful"]:
                click.echo(f"    {item['id']}: {item['helpful']}/{item['total']} helpful")

        if s["top_unhelpful"]:
            click.echo("\n  Top unhelpful:")
            for item in s["top_unhelpful"]:
                click.echo(f"    {item['id']}: {item['unhelpful']}/{item['total']} unhelpful")

        if s["entry_type_breakdown"]:
            click.echo("\n  By entry type:")
            for item in s["entry_type_breakdown"]:
                click.echo(f"    {item['type']}: {item['helpful']}/{item['count']} helpful")

        if s["pattern_type_breakdown"]:
            click.echo("\n  By pattern type:")
            for item in s["pattern_type_breakdown"]:
                click.echo(f"    {item['type']}: {item['helpful']}/{item['count']} helpful")

        conn.close()
        return

    # Validate required args for recording feedback
    if not id_str or not helpful_str:
        click.echo("Usage: cortex feedback <id> <yes|no> [--context '...']", err=True)
        click.echo("       cortex feedback --stats", err=True)
        conn.close()
        sys.exit(1)

    # Parse ID
    entry_id = None
    distillation_id = None
    if id_str.lower().startswith("d"):
        try:
            distillation_id = int(id_str[1:])
        except ValueError:
            click.echo(f"Invalid distillation ID: {id_str}", err=True)
            conn.close()
            sys.exit(1)
    else:
        try:
            entry_id = int(id_str)
        except ValueError:
            click.echo(f"Invalid entry ID: {id_str}", err=True)
            conn.close()
            sys.exit(1)

    # Parse helpful
    if helpful_str.lower() in ("yes", "y", "1", "true"):
        helpful = True
    elif helpful_str.lower() in ("no", "n", "0", "false"):
        helpful = False
    else:
        click.echo(f"Invalid value for helpful: {helpful_str}. Use 'yes' or 'no'.", err=True)
        conn.close()
        sys.exit(1)

    try:
        feedback_id = record_feedback(
            conn,
            entry_id=entry_id,
            distillation_id=distillation_id,
            helpful=helpful,
            context=context,
        )

        new_conf = adjust_confidence_from_feedback(
            conn,
            entry_id=entry_id,
            distillation_id=distillation_id,
            helpful=helpful,
        )

        label = f"D{distillation_id}" if distillation_id else f"E{entry_id}"
        verdict = "helpful" if helpful else "not helpful"
        click.echo(f"Feedback recorded: {label} marked as {verdict}")
        if new_conf is not None:
            click.echo(f"  Confidence adjusted to {new_conf:.2f}")
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        conn.close()
        sys.exit(1)

    conn.close()


@main.command()
def status():
    """Show Cortex status: entry counts, last ingest/distill, DB size."""
    _ensure_initialized()

    import datetime as _dt
    import time as _time

    from cortex.config import PROJECTS_DIR
    from cortex.db import get_connection

    conn = get_connection(DB_PATH)

    entry_count = conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
    distill_count = conn.execute("SELECT COUNT(*) FROM distillations").fetchone()[0]
    undistilled = conn.execute(
        "SELECT COUNT(*) FROM entries WHERE distilled_at IS NULL"
    ).fetchone()[0]

    projects = conn.execute(
        "SELECT source_project, COUNT(*) FROM entries "
        "GROUP BY source_project ORDER BY COUNT(*) DESC LIMIT 5"
    ).fetchall()

    last_entry = conn.execute(
        "SELECT created_at FROM entries ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    last_distill = conn.execute(
        "SELECT created_at FROM distillations ORDER BY created_at DESC LIMIT 1"
    ).fetchone()

    db_size = DB_PATH.stat().st_size if DB_PATH.exists() else 0

    # Stale-ingest health check: compare the most recent entry against the
    # most recent session JSONL on disk. If sessions are newer than entries,
    # ingest has fallen behind.
    health_warning = None
    try:
        last_entry_ts = (
            _dt.datetime.fromisoformat(last_entry[0]).timestamp() if last_entry else 0
        )
        newest_session_mtime = 0.0
        if PROJECTS_DIR.exists():
            for fp in PROJECTS_DIR.rglob("*.jsonl"):
                try:
                    m = fp.stat().st_mtime
                except OSError:
                    continue
                if m > newest_session_mtime:
                    newest_session_mtime = m
        if newest_session_mtime > 0 and newest_session_mtime > last_entry_ts + 6 * 3600:
            lag_hours = (newest_session_mtime - last_entry_ts) / 3600
            health_warning = (
                f"Newest Claude session is {lag_hours:.1f}h newer than most recent ingest. "
                f"Run: cortex ingest"
            )
    except Exception:  # noqa: BLE001 — health check must never crash status
        pass

    click.echo(f"Cortex Status")
    click.echo(f"  Database:        {DB_PATH}")
    click.echo(f"  DB size:         {db_size / 1024:.1f} KB")
    click.echo(f"  Entries:         {entry_count}")
    click.echo(f"  Distillations:   {distill_count}")
    click.echo(f"  Undistilled:     {undistilled}")
    click.echo(f"  Last entry:      {last_entry[0] if last_entry else 'never'}")
    click.echo(f"  Last distill:    {last_distill[0] if last_distill else 'never'}")

    if projects:
        click.echo(f"  Top projects:")
        for proj, count in projects:
            click.echo(f"    {proj or '(no project)'}: {count}")

    if health_warning:
        click.echo()
        click.echo(f"  ! {health_warning}")

    conn.close()


def _ensure_initialized():
    """Check that Cortex has been initialized."""
    if not DB_PATH.exists():
        click.echo("Cortex not initialized. Run 'cortex init' first.", err=True)
        sys.exit(1)

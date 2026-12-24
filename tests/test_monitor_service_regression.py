"""Regression tests for telemetry database initialization and monitoring.

These tests exercise backend.services.monitor_service against temporary SQLite
files only. They must never write to the tracked data/monitor.db.
"""

import json
import shutil
import sqlite3
from pathlib import Path

import pytest

import backend.services.monitor_service as monitor_service


EXPECTED_COLUMNS = {
    "id",
    "timestamp",
    "model",
    "agent",
    "prompt_tokens",
    "output_tokens",
    "thinking_tokens_estimated",
    "tool_calls",
    "tool_result_bytes",
    "total_duration",
    "load_duration",
    "prompt_eval_duration",
    "eval_duration",
    "context_limit",
    "cancelled",
    "breakdown",
}


@pytest.fixture
def temp_monitor_db(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    db_path = data_dir / "monitor.db"
    monkeypatch.setattr(monitor_service, "DATA_DIR", data_dir)
    monkeypatch.setattr(monitor_service, "MONITOR_DB", db_path)
    return db_path


def _columns(db_path):
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        return [row[1] for row in con.execute("PRAGMA table_info(generations)")]
    finally:
        con.close()


def _tables(db_path):
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        return {
            row[0]
            for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        con.close()


def test_initialize_database_creates_schema_in_temporary_location(temp_monitor_db):
    assert not temp_monitor_db.exists()

    monitor_service.initialize_database()

    assert temp_monitor_db.is_file()
    columns = _columns(temp_monitor_db)
    assert EXPECTED_COLUMNS.issubset(set(columns))
    assert "generations" in _tables(temp_monitor_db)


def test_initialize_database_is_idempotent_and_preserves_rows(temp_monitor_db):
    monitor_service.initialize_database()
    row_id = monitor_service.save_generation(
        {"model": "kay:latest", "agent": "chat", "prompt_tokens": 4}
    )
    assert row_id is not None
    columns_before = _columns(temp_monitor_db)

    monitor_service.initialize_database()
    monitor_service.initialize_database()

    assert _columns(temp_monitor_db) == columns_before
    assert len(monitor_service.get_history()) == 1


def test_empty_database_monitoring_summary_and_history(temp_monitor_db):
    monitor_service.initialize_database()

    history = monitor_service.get_history()
    summary = monitor_service.get_summary()

    assert history == []
    assert summary["totals"]["total_generations"] == 0
    assert summary["recent"] == []
    assert summary["context_limit"] == monitor_service.CONTEXT_WINDOW


def test_save_generation_then_monitoring_summary_and_history(temp_monitor_db):
    first_id = monitor_service.save_generation(
        {
            "model": "kay:latest",
            "agent": "coding",
            "prompt_tokens": 10,
            "output_tokens": 20,
            "thinking_tokens_estimated": 5,
            "tool_calls": 1,
            "tool_result_bytes": 100,
            "total_duration": 1000,
            "load_duration": 100,
            "prompt_eval_duration": 200,
            "eval_duration": 300,
            "cancelled": False,
            "breakdown": {"system": 2, "conversation": 3, "current_prompt": 4},
        }
    )
    second_id = monitor_service.save_generation(
        {
            "model": "qwen3.5:2b",
            "agent": "research",
            "prompt_tokens": 30,
            "output_tokens": 40,
            "thinking_tokens_estimated": 15,
            "tool_calls": 2,
            "tool_result_bytes": 200,
            "total_duration": 2000,
            "load_duration": 300,
            "prompt_eval_duration": 400,
            "eval_duration": 500,
            "cancelled": True,
            "breakdown": {"system": 6},
        }
    )

    assert second_id > first_id

    history = monitor_service.get_history()
    assert [row["id"] for row in history] == [second_id, first_id]
    assert history[0]["model"] == "qwen3.5:2b"
    assert history[0]["agent"] == "research"
    assert history[0]["cancelled"] == 1
    assert json.loads(history[0]["breakdown"]) == {"system": 6}

    summary = monitor_service.get_summary()
    totals = summary["totals"]
    assert totals["total_generations"] == 2
    assert totals["total_prompt_tokens"] == 40
    assert totals["total_output_tokens"] == 60
    assert totals["total_thinking_tokens"] == 20
    assert totals["total_tool_calls"] == 3
    assert totals["total_tool_result_bytes"] == 300
    assert totals["total_duration"] == 3000
    assert totals["average_prompt_tokens"] == 20.0
    assert totals["average_output_tokens"] == 30.0
    assert [row["id"] for row in summary["recent"]] == [second_id, first_id]


def test_repository_monitor_db_initializes_and_monitors_on_a_copy(tmp_path, monkeypatch):
    """Run initialization/monitoring against a copy of the tracked database.

    This exercises the post-reset database schema without writing to the tracked file.
    """
    repo_db = Path(__file__).resolve().parents[1] / "data" / "monitor.db"
    assert repo_db.is_file(), "tracked data/monitor.db is missing"

    copied_db = tmp_path / "monitor.db"
    shutil.copyfile(repo_db, copied_db)
    monkeypatch.setattr(monitor_service, "MONITOR_DB", copied_db)
    monkeypatch.setattr(monitor_service, "DATA_DIR", tmp_path)

    assert EXPECTED_COLUMNS.issubset(set(_columns(copied_db)))

    prior_count = len(monitor_service.get_history())
    monitor_service.initialize_database()
    history = monitor_service.get_history()
    summary = monitor_service.get_summary()

    assert len(history) == prior_count
    assert summary["totals"]["total_generations"] == prior_count
    assert EXPECTED_COLUMNS.issubset(set(_columns(copied_db)))

    new_id = monitor_service.save_generation(
        {"model": "kay:latest", "agent": "chat", "prompt_tokens": 1}
    )
    assert new_id is not None
    assert monitor_service.get_history()[0]["id"] == new_id
    assert monitor_service.get_summary()["totals"]["total_generations"] == prior_count + 1

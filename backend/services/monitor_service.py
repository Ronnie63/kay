import sqlite3
import json

from datetime import datetime, timezone

from backend.config import (
    MONITOR_DB,
    DATA_DIR,
    CONTEXT_WINDOW
)


def initialize_database():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(MONITOR_DB) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS generations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model TEXT,
                agent TEXT DEFAULT 'chat',
                prompt_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                thinking_tokens_estimated INTEGER DEFAULT 0,
                tool_calls INTEGER DEFAULT 0,
                tool_result_bytes INTEGER DEFAULT 0,
                total_duration INTEGER DEFAULT 0,
                load_duration INTEGER DEFAULT 0,
                prompt_eval_duration INTEGER DEFAULT 0,
                eval_duration INTEGER DEFAULT 0,
                context_limit INTEGER DEFAULT 8192,
                cancelled INTEGER DEFAULT 0,
                breakdown TEXT
            )
        """)

        # Migrate existing databases without deleting old records.
        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(generations)"
            ).fetchall()
        }

        if "agent" not in columns:
            connection.execute("""
                ALTER TABLE generations
                ADD COLUMN agent TEXT DEFAULT 'chat'
            """)

        connection.commit()


def estimate_tokens(text):
    """
    Rough estimate only.
    This is not a Qwen tokenizer.
    """

    if not text:
        return 0

    return max(1, len(text) // 4)


def estimate_breakdown(messages):
    categories = {
        "system": 0,
        "conversation": 0,
        "current_prompt": 0,
        "tool_definitions": 0,
        "tool_results": 0
    }

    for index, message in enumerate(messages):
        role = message.get("role", "")
        content = message.get("content", "")

        if not isinstance(content, str):
            content = json.dumps(
                content,
                ensure_ascii=False
            )

        tokens = estimate_tokens(content)

        if role == "system":
            categories["system"] += tokens

        elif role == "user" and index == len(messages) - 1:
            categories["current_prompt"] += tokens

        elif role == "tool":
            categories["tool_results"] += tokens

        else:
            categories["conversation"] += tokens

    return categories


def save_generation(data):
    initialize_database()

    with sqlite3.connect(MONITOR_DB) as connection:
        cursor = connection.execute("""
            INSERT INTO generations (
                timestamp,
                model,
                agent,
                prompt_tokens,
                output_tokens,
                thinking_tokens_estimated,
                tool_calls,
                tool_result_bytes,
                total_duration,
                load_duration,
                prompt_eval_duration,
                eval_duration,
                context_limit,
                cancelled,
                breakdown
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now(timezone.utc).isoformat(),
            data.get("model"),
            data.get("agent", "chat"),
            data.get("prompt_tokens", 0),
            data.get("output_tokens", 0),
            data.get("thinking_tokens_estimated", 0),
            data.get("tool_calls", 0),
            data.get("tool_result_bytes", 0),
            data.get("total_duration", 0),
            data.get("load_duration", 0),
            data.get("prompt_eval_duration", 0),
            data.get("eval_duration", 0),
            CONTEXT_WINDOW,
            int(data.get("cancelled", False)),
            json.dumps(data.get("breakdown", {}))
        ))

        connection.commit()
        return cursor.lastrowid


def get_summary():
    initialize_database()

    with sqlite3.connect(MONITOR_DB) as connection:
        connection.row_factory = sqlite3.Row

        totals = connection.execute("""
            SELECT
                COUNT(*) AS total_generations,
                SUM(prompt_tokens) AS total_prompt_tokens,
                SUM(output_tokens) AS total_output_tokens,
                SUM(thinking_tokens_estimated) AS total_thinking_tokens,
                SUM(tool_calls) AS total_tool_calls,
                SUM(tool_result_bytes) AS total_tool_result_bytes,
                SUM(total_duration) AS total_duration,
                AVG(prompt_tokens) AS average_prompt_tokens,
                AVG(output_tokens) AS average_output_tokens
            FROM generations
        """).fetchone()

        recent = connection.execute("""
            SELECT *
            FROM generations
            ORDER BY id DESC
            LIMIT 20
        """).fetchall()

        return {
            "context_limit": CONTEXT_WINDOW,
            "totals": dict(totals),
            "recent": [
                dict(row)
                for row in recent
            ]
        }


def get_history():
    initialize_database()

    with sqlite3.connect(MONITOR_DB) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT *
            FROM generations
            ORDER BY id DESC
            LIMIT 100
        """).fetchall()

        return [
            dict(row)
            for row in rows
        ]
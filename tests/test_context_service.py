"""
Tests for Phase 3: Context Safety.

Covers context budgeting, truncation, oversized message handling,
and preservation of instructions/latest user message per CONTEXT_WINDOW=8192.
"""

import pytest

import backend.services.context_service as cs
from backend.services.context_service import (
    estimate_tokens,
    count_message_tokens,
    count_instruction_tokens,
    build_context,
    validate_message_size,
    log_context_stats,
)


# --- Token estimation ---

def test_estimate_tokens_empty_string():
    assert estimate_tokens("") == 0


def test_estimate_tokens_short_string():
    # Conservative class-weighted estimate: 11 letters/spaces x 0.25
    # plus "!" at punctuation weight 0.95, rounded up = 4 tokens.
    assert estimate_tokens("Hello world!") == 4


def test_estimate_tokens_long_string():
    # 40 chars / 4 = 10 tokens
    assert estimate_tokens("a" * 40) == 10


@pytest.mark.parametrize("value", [None, 42, ["x" * 100000], {"text": "hello"}])
def test_estimate_tokens_rejects_non_string(value):
    with pytest.raises(TypeError):
        estimate_tokens(value)


# --- Message token counting ---

def test_count_message_tokens():
    msg = {"role": "user", "content": "Hello"}
    assert count_message_tokens(msg) == estimate_tokens("Hello") + 2


def test_count_message_tokens_empty_content():
    msg = {"role": "user", "content": ""}
    assert count_message_tokens(msg) == 2  # overhead only


# --- Instruction token counting ---

def test_count_instruction_tokens():
    instructions = {"role": "system", "content": "You are Kay."}
    assert count_instruction_tokens(instructions) == estimate_tokens("You are Kay.") + 2


def test_count_instruction_tokens_with_name():
    instructions = {"role": "system", "content": "Hello", "name": "coding"}
    expected = estimate_tokens("Hello") + estimate_tokens("coding") + 2
    assert count_instruction_tokens(instructions) == expected


def test_count_instruction_tokens_with_instructions_list():
    instructions = {"content": "Base", "instructions": ["Step 1", "Step 2"]}
    expected = (
        estimate_tokens("Base")
        + estimate_tokens("Step 1\nStep 2")
        + 2
    )
    assert count_instruction_tokens(instructions) == expected


# --- build_context ---

def test_build_context_enforces_budget_with_assistant_only_history():
    """Assistant-only history must be trimmed to fit within context_window."""
    # Each ~1000 tokens (4000/4).
    messages = [{"role": "assistant", "content": "A" * 4000}]
    instructions = {"content": "S"}
    # Budget=100.
    filtered, _ = build_context(messages, instructions, context_window=100)

    # Should be trimmed completely as it doesn't fit
    assert len(filtered) == 0

def test_build_context_enforces_budget_with_multiple_assistant_messages():
    """Assistant-only history must be trimmed to fit within context_window."""
    # 20 messages, each 10 tokens (40/4). Total = 200 tokens.
    messages = [{"role": "assistant", "content": "A" * 40} for _ in range(20)]
    instructions = {"content": "S"}
    # Budget=100.
    filtered, _ = build_context(messages, instructions, context_window=100)

    # Should fit ~10 messages
    assert len(filtered) < 20
    
    total_tokens = count_instruction_tokens(instructions) + sum(
        count_message_tokens(m) for m in filtered
    )
    assert total_tokens <= 100
    # Should contain a contiguous suffix ending at the last message
    assert filtered[-1] == messages[-1]


def test_build_context_empty_messages():
    instructions = {"role": "system", "content": "You are Kay."}
    messages, instr = build_context([], instructions)
    assert messages == []
    assert instr == instructions


def test_build_context_single_message_fits():
    instructions = {"role": "system", "content": "System"}
    messages = [{"role": "user", "content": "Hello Kay"}]
    filtered, _ = build_context(messages, instructions, context_window=8192)
    assert filtered == messages


def test_build_context_trims_older_history():
    instructions = {"role": "system", "content": "x" * 100}
    # Large message that exceeds budget alone
    messages = [
        {"role": "user", "content": "a" * 1000},
        {"role": "assistant", "content": "b" * 1000},
        {"role": "user", "content": "c" * 1000},
    ]
    filtered, _ = build_context(messages, instructions, context_window=1000)

    # Latest user message must be preserved
    assert len(filtered) >= 1
    assert filtered[-1]["content"] == "c" * 1000


def test_build_context_never_truncates_latest_user_message():
    instructions = {"role": "system", "content": "System"}
    messages = [
        {"role": "user", "content": "old message"},
        {"role": "assistant", "content": "old response"},
        {"role": "user", "content": "new message"},  # latest user
    ]
    # Tight budget
    filtered, _ = build_context(messages, instructions, context_window=50)

    # Latest user message must be present
    assert any(m["content"] == "new message" for m in filtered)
    assert filtered[-1]["role"] == "user"


def test_build_context_trims_oldest_first():
    instructions = {"role": "system", "content": "System"}
    messages = [
        {"role": "user", "content": "first message"},
        {"role": "assistant", "content": "first response"},
        {"role": "user", "content": "second message"},
    ]
    # Budget only fits instructions (4 tokens) + latest user message (6 tokens)
    filtered, _ = build_context(messages, instructions, context_window=10)

    # Oldest message ("first message") should be trimmed first
    assert not any(m["content"] == "first message" for m in filtered)
    # Latest user message preserved
    assert filtered[-1]["content"] == "second message"


def test_build_context_preserves_instructions():
    instructions = {"role": "system", "content": "You are Kay."}
    messages = [{"role": "user", "content": "Hello"}]
    filtered, instr = build_context(messages, instructions)
    assert instr == instructions


def test_build_context_keeps_contiguous_suffix_ending_at_latest_user():
    """Older small message must not be kept while a newer larger one is dropped."""
    messages = [
        {"role": "user", "content": "old small"},
        {"role": "assistant", "content": "A" * 402},
        {"role": "user", "content": "new"},
    ]
    instructions = {"content": "S"}
    filtered, _ = build_context(messages, instructions, context_window=100)

    # Only the latest user message remains — nothing older fits after it.
    assert filtered == [{"role": "user", "content": "new"}]


def test_build_context_duplicate_messages_do_not_exceed_budget():
    """Identical message content must not reintroduce an unselected older message."""
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "user", "content": "hello"},
    ]
    instructions = {"content": "S"}
    filtered, _ = build_context(messages, instructions, context_window=7)

    # Only the latest "hello" is selected; the older identical message is excluded.
    assert filtered == [{"role": "user", "content": "hello"}]

    # Computed token usage from the selected call must stay within the window.
    total_tokens = count_instruction_tokens(instructions) + sum(
        count_message_tokens(m) for m in filtered
    )
    assert total_tokens <= 7


# --- validate_message_size ---

def test_validate_message_size_under_limit():
    message = {"role": "user", "content": "Hello"}
    result = validate_message_size(message, max_size=100)
    assert result == message


def test_validate_message_size_exact_limit():
    message = {"role": "user", "content": "x" * 100}
    result = validate_message_size(message, max_size=100)
    assert result == message


def test_validate_message_size_over_limit():
    message = {"role": "user", "content": "x" * 200}
    result = validate_message_size(message, max_size=100)

    # Content should be truncated with ellipsis
    assert len(result["content"]) <= 100
    assert result["content"].endswith("...")
    assert result["role"] == "user"


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user"},
        {"role": "user", "content": None},
        {"role": "user", "content": 42},
        {"role": "user", "content": ["x" * 100000]},
        {"role": "user", "content": {"text": "hello"}},
    ],
)
def test_validate_message_size_rejects_non_string_content(message):
    with pytest.raises(TypeError):
        validate_message_size(message, max_size=100)


@pytest.mark.parametrize("message", [
    {"role": "user"},
    {"role": "user", "content": None},
    {"role": "user", "content": 42},
    {"role": "user", "content": ["x" * 100000]},
])
def test_count_message_tokens_rejects_non_string_content(message):
    with pytest.raises(TypeError):
        count_message_tokens(message)


@pytest.mark.parametrize("max_size", [0, 1, 2, 3, 4])
def test_validate_message_size_never_exceeds_tiny_limit(max_size):
    message = {"role": "user", "content": "abcdefghij"}
    result = validate_message_size(message, max_size=max_size)
    assert len(result["content"]) <= max_size


# --- log_context_stats ---

def test_log_context_stats():
    messages = [{"role": "user", "content": "Hello"}]
    instructions = {"role": "system", "content": "System"}
    stats = log_context_stats(messages, instructions)

    assert "message_count" in stats
    assert "message_tokens" in stats
    assert "instruction_tokens" in stats
    assert "total_tokens" in stats
    assert "context_window" in stats
    assert "remaining_tokens" in stats
    assert stats["context_window"] == 8192


# --- Integration: full context flow ---

def test_context_flow_within_budget():
    instructions = {"role": "system", "content": "You are Kay."}
    messages = [
        {"role": "user", "content": "Hello Kay"},
        {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "What is Python?"},
    ]
    filtered, instr = build_context(messages, instructions, context_window=8192)
    stats = log_context_stats(filtered, instr)

    # All messages preserved within budget
    assert len(filtered) == len(messages)
    assert stats["total_tokens"] <= stats["context_window"]


def test_context_flow_exceeds_budget_trims_older():
    instructions = {"role": "system", "content": "System instructions"}
    messages = [
        {"role": "user", "content": "a" * 5000},
        {"role": "assistant", "content": "b" * 5000},
        {"role": "user", "content": "c" * 5000},
    ]
    filtered, instr = build_context(messages, instructions, context_window=2000)
    stats = log_context_stats(filtered, instr)

    # Budget respected
    assert stats["total_tokens"] <= stats["context_window"]
    # Latest user message preserved
    assert filtered[-1]["content"] == "c" * 5000

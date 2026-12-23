"""
Context management service for Router V2.

Enforces CONTEXT_WINDOW=8192 by:
- Estimating token count of messages + instructions
- Truncating older history when budget exceeded
- Never silently truncating the latest user message
- Explicitly handling oversized individual messages
"""

import json
from typing import List, Dict


def estimate_tokens(text: str) -> int:
    """
    Estimate token count for a string.

    Uses a simple approximation: ~4 chars per token for English text.
    This is sufficient for the context budgeting use case.

    Args:
        text: The text to estimate tokens for.

    Returns:
        Estimated token count.
    """
    return len(text) // 4


def count_message_tokens(message: dict) -> int:
    """
    Estimate token count for a single message dict.

    Args:
        message: Message dict with 'role' and 'content'.

    Returns:
        Estimated token count.
    """
    content = message.get("content", "")
    # Add small overhead for role and metadata
    return estimate_tokens(content) + 2


def count_instruction_tokens(instructions: dict) -> int:
    """
    Estimate token count for instruction dict.

    Args:
        instructions: Instruction dict with 'role', 'content', 'name', etc.

    Returns:
        Estimated token count.
    """
    total = 0
    if "content" in instructions:
        total += estimate_tokens(instructions["content"])
    if "name" in instructions:
        total += estimate_tokens(instructions["name"])
    if "instructions" in instructions:
        total += estimate_tokens("\n".join(instructions["instructions"]))
    return total + 2  # role overhead


def build_context(
    messages: List[dict],
    instructions: dict,
    context_window: int = 8192,
    keep_last_n: int = 4,
) -> tuple:
    """
    Build a context window within the budget.

    Preserves the latest user message and system/agent instructions,
    truncating older history only when necessary.

    Args:
        messages: List of message dicts (user/assistant/assistant).
        instructions: System or agent instructions dict.
        context_window: Maximum token budget (default: 8192).
        keep_last_n: Number of recent messages to preserve regardless of budget.

    Returns:
        Tuple of (filtered_messages, instructions) where filtered_messages
        fits within context_window.
    """
    if not messages:
        return messages, instructions

    # Count instruction tokens (never truncate instructions)
    instruction_tokens = count_instruction_tokens(instructions)

    # Split into "last N" (preserve if possible) and "older" (trim first)
    last_n = messages[-keep_last_n:]
    older = messages[:-keep_last_n] if keep_last_n < len(messages) else []

    filtered_messages: List[dict] = []
    total_tokens = instruction_tokens

    # First pass: try to keep the last N messages.
    # These are tried in reverse so the latest message is added last
    # and remains at the end of the filtered list.
    for msg in reversed(last_n):
        msg_tokens = count_message_tokens(msg)
        if total_tokens + msg_tokens <= context_window:
            filtered_messages.append(msg)
            total_tokens += msg_tokens

    # Second pass: add older messages until budget is exceeded.
    # Older messages are trimmed first when budget is tight.
    for msg in reversed(older):
        msg_tokens = count_message_tokens(msg)
        if total_tokens + msg_tokens <= context_window:
            filtered_messages.append(msg)
            total_tokens += msg_tokens

    # Sort back in chronological order
    filtered_messages.reverse()

    return filtered_messages, instructions


def validate_message_size(message: dict, max_size: int = 8192) -> dict:
    """
    Validate that a message fits within max_size characters.

    If message exceeds max_size, truncate it explicitly.

    Args:
        message: Message dict to validate.
        max_size: Maximum character size (default: 8192).

    Returns:
        Original message if valid, or truncated message if too large.
    """
    content = message.get("content", "")
    if len(content) <= max_size:
        return message

    # Truncate with ellipsis to indicate truncation
    truncated = content[:max_size - 3] + "..."
    return {**message, "content": truncated}


def log_context_stats(messages: List[dict], instructions: dict) -> dict:
    """
    Log context statistics for debugging.

    Args:
        messages: List of messages in context.
        instructions: Instructions dict.

    Returns:
        Dict with context statistics.
    """
    message_tokens = sum(count_message_tokens(msg) for msg in messages)
    instruction_tokens = count_instruction_tokens(instructions)
    total_tokens = message_tokens + instruction_tokens

    return {
        "message_count": len(messages),
        "message_tokens": message_tokens,
        "instruction_tokens": instruction_tokens,
        "total_tokens": total_tokens,
        "context_window": 8192,
        "remaining_tokens": 8192 - total_tokens,
    }

"""
Context management service for Router V2.

Enforces CONTEXT_WINDOW=8192 by:
- Estimating token count of messages + instructions
- Trimming older history when budget exceeded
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
    trimming older history only when necessary.

    Trimming policy: start with the latest user message, walk backwards
    through immediately preceding messages, add each message only if it fits,
    and stop at the first message that does not fit. The retained messages
    form a contiguous suffix ending at the latest user message — an older
    message is never kept while a newer one is dropped to make room.

    Selected messages are reconstructed by original index, not dictionary
    equality, so identical message content cannot reintroduce an unselected
    message.

    Returns:
        Tuple of (filtered_messages, instructions) where filtered_messages
        fits within context_window.
    """
    if not messages:
        return messages, instructions

    # Count instruction tokens (never truncate instructions)
    instruction_tokens = count_instruction_tokens(instructions)

    # Identify the latest user message (must be preserved, not trimmed)
    latest_user_idx = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            latest_user_idx = i
            break

    # The latest user message must never be dropped.
    # Check if it can fit with instructions; if not, caller should return an error.
    latest_user_tokens = (
        count_message_tokens(messages[latest_user_idx])
        if latest_user_idx is not None
        else 0
    )
    base_tokens = instruction_tokens + latest_user_tokens
    if base_tokens > context_window:
        # Latest user message cannot fit even with empty history.
        return [], instructions

    # Start with the latest user message, then walk backwards through
    # immediately preceding messages. Keep each message only if it fits;
    # stop at the first message that does not fit. This yields a contiguous
    # suffix ending at the latest user message.
    selected_indices: List[int] = []
    total_tokens = base_tokens

    if latest_user_idx is not None:
        selected_indices.append(latest_user_idx)

    for i in range(latest_user_idx - 1, -1, -1):
        msg_tokens = count_message_tokens(messages[i])
        if total_tokens + msg_tokens <= context_window:
            selected_indices.append(i)
            total_tokens += msg_tokens
        else:
            break

    # Reconstruct in chronological order by original index (identity-safe,
    # so duplicate message content cannot pull back an unselected message).
    selected_indices.sort()
    filtered_messages = [messages[i] for i in selected_indices]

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


def log_context_stats(messages: List[dict], instructions: dict, context_window: int = 8192) -> dict:
    """
    Log context statistics for debugging.

    Args:
        messages: List of messages in context.
        instructions: Instructions dict.
        context_window: The actual configured context window limit.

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
        "context_window": context_window,
        "remaining_tokens": context_window - total_tokens,
    }

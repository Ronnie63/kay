"""
Context management service for Router V2.

Enforces CONTEXT_WINDOW=8192 by:
- Estimating token count of messages + instructions
- Trimming older history when budget exceeded
- Never silently truncating the latest user message
- Explicitly handling oversized individual messages
"""

import json
import math
import re
from typing import List, Dict

# Character classes whose token density differs sharply from plain ASCII
# prose. Weights in estimate_tokens() were calibrated by measuring this
# app's model (kay:latest, Qwen3.5) through Ollama: chars/4 underestimated
# Polish by ~1.4x, CJK by ~2x, emoji by ~3.4x, digits by ~4x and JSON by
# ~2x, which could push a "budgeted" prompt far past CONTEXT_WINDOW.
_CJK_RE = re.compile(
    r"[\u1100-\u11FF\u2E80-\uA4CF\uAC00-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF00-\uFF60]"
)
_EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\u2300-\u23FF\uFE0F\u200D]")
_NONASCII_RE = re.compile(r"[^\x00-\x7F]")
_DIGIT_RE = re.compile(r"[0-9]")
_PUNCT_RE = re.compile(r"[!-/:-@\[-\`{-~]")
_CONTROL_RE = re.compile(r"[\t\n\r\f\v]")


def _char_class_counts(text: str) -> dict:
    """Partition text into disjoint character classes (counts sum to len)."""
    cjk = len(_CJK_RE.findall(text))
    emoji = len(_EMOJI_RE.findall(text))
    other_nonascii = len(_NONASCII_RE.findall(text)) - cjk - emoji
    digits = len(_DIGIT_RE.findall(text))
    punct = len(_PUNCT_RE.findall(text))
    control = len(_CONTROL_RE.findall(text))
    rest = len(text) - (cjk + emoji + other_nonascii + digits + punct + control)
    return {
        "rest": rest,
        "digits": digits,
        "punct": punct,
        "control": control,
        "cjk": cjk,
        "emoji": emoji,
        "other_nonascii": other_nonascii,
    }


def estimate_tokens(text: str) -> int:
    """
    Conservatively estimate token count for a string.

    This is the context-budget estimator, so it errs high: weighted
    per character class (digits, punctuation, CJK, emoji and other
    non-ASCII cost more than plain ASCII letters/spaces), calibrated
    against measured kay:latest (Qwen3.5) token counts. It is not an
    exact tokenizer; it is a safety-oriented upper estimate.
    """
    if not isinstance(text, str):
        raise TypeError("Token estimation requires text to be a string.")
    if not text:
        return 0
    weights = {
        "rest": 0.25,
        "digits": 1.25,
        "punct": 0.95,
        "control": 0.4,
        "cjk": 0.75,
        "emoji": 2.5,
        "other_nonascii": 1.1,
    }
    counts = _char_class_counts(text)
    return math.ceil(sum(counts[key] * weights[key] for key in weights))


def count_message_tokens(message: dict) -> int:
    """
    Estimate token count for a single message dict.

    Args:
        message: Message dict with 'role' and 'content'.

    Returns:
        Estimated token count.
    """
    content = message.get("content")
    if not isinstance(content, str):
        raise TypeError("Message content must be a string.")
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

    # If there is a user message, we start from it as the "anchor" (must be preserved).
    # If not, we start from the very last message to enforce the budget sequentially.
    if latest_user_idx is not None:
        latest_user_tokens = count_message_tokens(messages[latest_user_idx])
        base_tokens = instruction_tokens + latest_user_tokens
        if base_tokens > context_window:
            # Latest user message cannot fit even with empty history.
            return [], instructions

        selected_indices: List[int] = [latest_user_idx]
        total_tokens = base_tokens
        start_idx = latest_user_idx - 1
    else:
        # No user message: everything is potentially trimmable.
        # Enforce budget by taking a contiguous suffix from the end.
        selected_indices: List[int] = []
        total_tokens = instruction_tokens
        start_idx = len(messages) - 1

    # Walk backwards from start_idx. Keep each message only if it fits;
    # stop at the first message that does not fit.
    for i in range(start_idx, -1, -1):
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
    content = message.get("content")
    if not isinstance(content, str):
        raise TypeError("Message content must be a string.")

    if len(content) <= max_size:
        return message

    # Truncate with ellipsis to indicate truncation while never exceeding max_size
    if max_size <= 3:
        truncated = "..."[:max_size]
    else:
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

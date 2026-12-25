"""
QA edge-case tests for Step 5 token estimation.

Additive to tests/test_token_estimation.py (which pins measured
kay:latest / Qwen3.5 actuals). These tests cover input shapes and
boundary relationships that the measured-actual file does not pin:

* whitespace-only input
* empty input for both estimators
* non-string rejection on the context-budget estimator
* conservative >= central relationship (context errs high, telemetry
  stays central)
* build_context exact budget boundary (nothing fits; latest user kept)
"""

import pytest

from backend.services.context_service import (
    build_context,
    count_message_tokens,
    count_instruction_tokens,
    estimate_tokens as ctx_estimate,
)
from backend.services.monitor_service import estimate_tokens as mon_estimate


@pytest.mark.parametrize(
    "text",
    ["   ", "\t\n\r ", " \t \n \t ", " "],
)
def test_whitespace_only_estimates(text):
    assert ctx_estimate(text) >= 1
    assert mon_estimate(text) >= 1


def test_empty_input_both_estimators():
    assert ctx_estimate("") == 0
    assert mon_estimate("") == 0


def test_context_estimator_rejects_non_string():
    with pytest.raises(TypeError):
        ctx_estimate(123)
    with pytest.raises(TypeError):
        ctx_estimate(None)


def test_context_estimate_is_conservative_relative_to_telemetry():
    """Context budget must never under-cut the central telemetry estimate."""
    samples = [
        "The quick brown fox.",
        "Zażółć gęślą jaźń.",
        "机器学习模型",
        "Hello 🚀🌍 world",
        "0123456789 1234567890",
        '{"key": "value", "n": 12345}',
        "def f(x):\n    return x\n",
        "   \t\n  ",
        "",
    ]
    for text in samples:
        assert ctx_estimate(text) >= mon_estimate(text), text


def test_count_message_and_instruction_tokens_use_context_estimator():
    msg = {"role": "user", "content": "Hello world!"}
    assert count_message_tokens(msg) == ctx_estimate("Hello world!") + 2
    instr = {"content": "You are Kay."}
    assert count_instruction_tokens(instr) == ctx_estimate("You are Kay.") + 2


def test_build_context_nothing_fits_returns_empty():
    filtered, _ = build_context(
        [{"role": "user", "content": "x" * 50000}],
        {"content": "sys"},
        context_window=10,
    )
    assert filtered == []


def test_build_context_keeps_latest_user_message_last():
    filtered, _ = build_context(
        [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "second"},
            {"role": "user", "content": "latest"},
        ],
        {"content": "sys"},
        context_window=200,
    )
    assert filtered[-1]["content"] == "latest"

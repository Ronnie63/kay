"""
Step 5 regression tests for token estimation.

The context-budget estimator (context_service.estimate_tokens) must be
conservative: never below the measured kay:latest (Qwen3.5) token count
for the sampled categories. The telemetry estimator
(monitor_service.estimate_tokens) must be a central estimate, close to
the measured count. Measured actuals below come from Ollama
/api/generate prompt_eval_count at 16x repetition minus the measured
~239-token template overhead (2026-12-25 probe).
"""

import pytest

from backend.services.context_service import build_context, estimate_tokens as ctx_estimate
from backend.services.monitor_service import estimate_breakdown, estimate_tokens as mon_estimate


# (unit, measured actual tokens at 16x repetition)
CATEGORIES = [
    ("The quick brown fox jumps over the lazy dog. Machine learning models process text by splitting it into small pieces called tokens. ", 384),
    ("Zażółć gęślą jaźń. Zaangażowany programista pisze kod, który obsługuje polskie znaki diakrytyczne oraz długie zdania. ", 640),
    ("机器学习模型将文本拆分为称为标记的小块。这是一个中文文本的例子，用于测试标记计数。", 336),
    ("機械学習モデルはテキストをトークンと呼ばれる小さな断片に分割します。", 256),
    ("Hello 👋🌍🚀✨🎉 emoji test 😀😃😄 plus flags 🇵🇱🇺🇸 family 👨‍👩‍👧‍👦 end ", 848),
    ("def f(x):\n    return len(x) // 4 + estimate_tokens(x)  # comment\n", 351),
    ("0123456789 1234567890 3.1415926535 1000000 42 2026-12-25 ", 911),
    ('{"key": "value", "n": 12345, "list": [1, 2, 3], "nested": {"a": true}} ', 576),
]


@pytest.mark.parametrize("unit,actual", CATEGORIES)
def test_context_estimate_is_conservative(unit, actual):
    assert ctx_estimate(unit * 16) >= actual


@pytest.mark.parametrize("unit,actual", CATEGORIES)
def test_monitor_estimate_is_central(unit, actual):
    estimate = mon_estimate(unit * 16)
    assert 0.6 * actual <= estimate <= 1.8 * actual


def test_context_estimate_beats_old_chars_div_4_on_risky_categories():
    for text in ["机器学习模型" * 20, "🚀" * 40, "1234567890" * 10, "zażółć" * 30]:
        assert ctx_estimate(text) > len(text) // 4


def test_estimators_edge_cases():
    assert ctx_estimate("") == 0
    assert mon_estimate("") == 0
    assert ctx_estimate("x") >= 1
    assert mon_estimate("x") >= 1
    assert ctx_estimate("a" * 100000) > 0
    assert mon_estimate("a" * 100000) > 0


def test_digits_and_emoji_cost_more_than_letters():
    letters = "abcdefghij" * 10
    assert ctx_estimate("1234567890" * 10) > ctx_estimate(letters)
    assert ctx_estimate("🚀" * 20) > ctx_estimate(letters[:20])
    assert mon_estimate("1234567890" * 10) > mon_estimate(letters)


def test_breakdown_uses_monitor_estimator():
    messages = [
        {"role": "system", "content": "You are Kay."},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "new question 12345"},
    ]
    breakdown = estimate_breakdown(messages)
    expected_total = sum(mon_estimate(m["content"]) for m in messages)
    assert sum(breakdown.values()) == expected_total
    assert breakdown["system"] == mon_estimate("You are Kay.")
    assert breakdown["current_prompt"] == mon_estimate("new question 12345")


def test_build_context_respects_budget_for_cjk_history():
    instructions = {"content": "System"}
    messages = [
        {"role": "user", "content": "机器学习模型" * 200},
        {"role": "assistant", "content": "机器学习模型" * 200},
        {"role": "user", "content": "新消息"},
    ]
    filtered, _ = build_context(messages, instructions, context_window=200)
    assert filtered[-1]["content"] == "新消息"
    total = ctx_estimate("System") + 2 + sum(ctx_estimate(m["content"]) + 2 for m in filtered)
    assert total <= 200

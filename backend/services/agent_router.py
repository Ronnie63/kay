import json
import re
from dataclasses import dataclass
from pathlib import Path
import httpx

from backend.config import (
    OLLAMA_URL,
    DEFAULT_MODEL
)

@dataclass(frozen=True)
class AgentDecision:
    name: str
    reason: str

@dataclass(frozen=True)
class IntentDecision:
    intent: str
    confidence: float
    reason: str


# Load routing configuration from backend/config/agent_keywords.json
CONFIG_PATH = (
    Path(__file__).resolve().parent.parent
    / "config"
    / "agent_keywords.json"
)


def load_router_config() -> dict:
    """Load agent descriptions, keywords, and priority from JSON."""

    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            config = json.load(file)

    except FileNotFoundError as error:
        raise RuntimeError(
            f"Agent configuration file not found: {CONFIG_PATH}"
        ) from error

    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"Invalid JSON in agent configuration: {error}"
        ) from error

    if not isinstance(config.get("agents"), dict):
        raise ValueError("Agent configuration must contain an agents object.")

    if not isinstance(config.get("priority"), list):
        raise ValueError("Agent configuration must contain a priority list.")

    return config


CONFIG = load_router_config()
AGENTS = CONFIG["agents"]
PRIORITY = tuple(CONFIG["priority"])

# KEYWORDS is genuinely used for keyword matching instead of reading AGENTS directly
KEYWORDS = {
    agent: tuple(details.get("keywords", []))
    for agent, details in AGENTS.items()
}

# Validate that every prioritized agent exists.
for agent in PRIORITY:
    if agent not in AGENTS:
        raise ValueError(
            f"Agent '{agent}' is listed in priority but missing from agents."
        )

# Per-agent confidence taken from configuration (default 0.70 for chat).
CONFIDENCE = {
    agent: float(details.get("confidence", 0.70))
    for agent, details in AGENTS.items()
}

# Shared mapping from detected intent to agent name. Used by both route_agent
# and route_agent_with_fallback so they can never disagree.
INTENT_TO_AGENT = {
    "coding": "coding",
    "research": "research",
    "creative": "creative",
    "analysis": "analysis",
    "conversation": "chat",
    "ambiguous": "chat",
}

# Configuration-driven coding rules extracted from AGENTS so detect_intent
# does not read the configuration dict repeatedly.
CODING_ACTIONS = tuple(AGENTS.get("coding", {}).get("actions", []))
CODING_CONTEXTS = tuple(AGENTS.get("coding", {}).get("contexts", []))
CODING_VERBS = tuple(AGENTS.get("coding", {}).get("verbs", []))


def normalize_text(text: str) -> str:
    """Normalize text for consistent keyword matching."""

    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)

    return f" {text.strip()} "


def get_latest_user_message(messages: list[dict]) -> str:
    """Retrieve the latest user message."""

    for message in reversed(messages):
        if message.get("role") != "user":
            continue

        content = message.get("content", "")

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            return " ".join(
                str(item.get("text", ""))
                if isinstance(item, dict)
                else str(item)
                for item in content
            ).strip()

    return ""


def detect_intent(messages: list[dict]) -> IntentDecision:
    """
    Detect what the user wants to accomplish.

    Intent detection is data-driven: agents are checked using their configured
    keywords and priority. This does not call an AI model.
    """

    raw_text = get_latest_user_message(messages)

    if not raw_text:
        return IntentDecision(
            intent="conversation",
            confidence=1.0,
            reason="No user message found."
        )

    text = normalize_text(raw_text)

    # 1. Detect ambiguous requests
    ambiguous_phrases = (
        "help",
        "help me",
        "continue",
        "go ahead",
        "do it",
        "make it better",
        "improve it",
        "what now",
        "next step",
    )

    if text.strip() in ambiguous_phrases:
        return IntentDecision(
            intent="ambiguous",
            confidence=0.40,
            reason="The request is too vague to determine a specific task."
        )

    # 2. Detect intent based on configured priority order
    for intent in PRIORITY:
        if intent == "coding":
            has_coding_action = any(
                normalize_text(keyword) in text
                for keyword in CODING_ACTIONS
            )

            has_coding_context = any(
                normalize_text(keyword) in text
                for keyword in CODING_CONTEXTS
            )

            if has_coding_action or (
                has_coding_context
                and any(word in text for word in CODING_VERBS)
            ):
                return IntentDecision(
                    intent="coding",
                    confidence=CONFIDENCE.get("coding", 0.95),
                    reason="Programming or technical task detected."
                )
        else:
            keywords = KEYWORDS.get(intent, ())

            keyword_match = any(
                normalize_text(keyword) in text
                for keyword in keywords
            )

            # Documented special case: a leading " find " phrase triggers
            # research intent even without a keyword match elsewhere.
            leading_find = intent == "research" and text.startswith(" find ")

            if keyword_match or leading_find:
                reason = "Information retrieval or research intent detected." if intent == "research" else \
                         "Creative generation intent detected." if intent == "creative" else \
                         "Reasoning or problem-solving intent detected." if intent == "analysis" else \
                         "Intent detected."

                return IntentDecision(
                    intent=intent,
                    confidence=CONFIDENCE.get(intent, 0.70),
                    reason=reason
                )

    # 3. Default intent
    return IntentDecision(
        intent="conversation",
        confidence=0.70,
        reason="No specific task intent detected."
    )


async def classify_intent_with_llm(
    messages: list[dict],
    model: str | None = None
) -> IntentDecision:
    """
    Use Ollama to classify an uncertain user request.
    """

    latest_message = get_latest_user_message(messages)

    if not latest_message:
        return IntentDecision(
            intent="conversation",
            confidence=1.0,
            reason="No user message found."
        )

    system_prompt = """
You are Kay's intent classification system.

Classify the user's request into exactly one category:

- chat: casual conversation or general questions
- coding: programming, debugging, or implementation
- research: research, fact-checking, or information gathering
- creative: creative writing, brainstorming, or conceptual design
- analysis: reasoning, comparisons, explanations, or evaluation

Return only valid JSON using this structure:

{
    "intent": "one category",
    "confidence": 0.0,
    "reason": "short explanation"
}

Confidence must be between 0.0 and 1.0.
Do not answer the user's actual request.
"""

    payload = {
        "model": model or DEFAULT_MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": latest_message
            }
        ],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0
        }
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload
        )

        response.raise_for_status()

    data = response.json()
    content = data.get("message", {}).get("content", "")

    result = json.loads(content)

    allowed_intents = {
        "chat",
        "coding",
        "research",
        "creative",
        "analysis"
    }

    intent = result.get("intent")
    confidence = float(result.get("confidence", 0.0))
    reason = str(result.get("reason", "LLM classification."))

    if intent not in allowed_intents:
        raise ValueError("Ollama returned an invalid intent.")

    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Ollama returned an invalid confidence score.")

    return IntentDecision(
        intent=intent,
        confidence=confidence,
        reason=reason
    )



def route_agent(messages: list[dict]) -> AgentDecision:
    """
    Select an agent using the detected user intent.

    - Uses detect_intent() to identify the task.
    - Maps detected intents to available agents.
    - Falls back to chat for general conversation.
    """

    intent = detect_intent(messages)

    agent_name = INTENT_TO_AGENT.get(
        intent.intent,
        "chat"
    )

    return AgentDecision(
        name=agent_name,
        reason=intent.reason
    )


async def route_agent_with_fallback(
    messages: list[dict],
    model: str | None = None
) -> AgentDecision:
    """
    Route using rule-based intent detection first.
    Use Ollama when the detected intent is uncertain.
    """

    rule_decision = detect_intent(messages)

    # Ordinary conversations do not need LLM classification.
    if rule_decision.intent == "conversation":
        return AgentDecision(
            name="chat",
            reason=rule_decision.reason
        )

    # Clear rule-based decisions do not need another model call.
    if rule_decision.confidence >= 0.80:
        return AgentDecision(
            name=INTENT_TO_AGENT.get(rule_decision.intent, "chat"),
            reason=rule_decision.reason
        )

    # Ask Ollama when the rule-based result is uncertain.
    try:
        llm_decision = await classify_intent_with_llm(
            messages,
            model=model
        )

        # Reject uncertain LLM classifications.
        if llm_decision.confidence < 0.70:
            return AgentDecision(
                name="chat",
                reason=(
                    "LLM confidence was too low. "
                    "Defaulting to chat."
                )
            )

        return AgentDecision(
            name=INTENT_TO_AGENT.get(llm_decision.intent, "chat"),
            reason=f"LLM fallback: {llm_decision.reason}"
        )

    except Exception as error:
        # Fail closed to chat when LLM is unavailable and the rule decision
        # was uncertain (non-conversation intent with confidence < 0.80).
        # This prevents preserving a potentially incorrect specialized agent
        # decision when the LLM cannot verify it.
        return AgentDecision(
            name="chat",
            reason=(
                f"LLM fallback unavailable: {error}. "
                f"Rule decision was {rule_decision.intent} (confidence {rule_decision.confidence:.2f}); "
                f"defaulting to chat for safety."
            )
        )

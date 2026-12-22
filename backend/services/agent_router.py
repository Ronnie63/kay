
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

    This is intent detection only. It does not call an AI model.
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

    # 1. Coding intent
    coding_actions = (
        "debug",
        "debugging",
        "fix",
        "refactor",
        "implement",
        "write code",
        "find the error",
        "find the bug",
        "traceback",
        "exception",
    )

    coding_context = (
        "python",
        "javascript",
        "typescript",
        "flutter",
        "dart",
        "html",
        "css",
        "fastapi",
        "function",
        "class",
        "code",
        "programming",
        "database",
        "endpoint",
        "api",
        "backend",
        "frontend",
        "script",
        "terminal",
        "git",
        "github",
        "ollama",
    )

    has_coding_action = any(
        normalize_text(keyword) in text
        for keyword in coding_actions
    )

    has_coding_context = any(
        normalize_text(keyword) in text
        for keyword in coding_context
    )

    if has_coding_action or (
        has_coding_context
        and any(word in text for word in (
            " explain ",
            " how ",
            " what ",
            " why ",
            " fix ",
            " find ",
            " create ",
            " build ",
            " write ",
        ))
    ):
        return IntentDecision(
            intent="coding",
            confidence=0.95,
            reason="Programming or technical task detected."
        )

    # 2. Research intent
    research_keywords = (
        "research",
        "find sources",
        "latest information",
        "current information",
        "academic paper",
        "research paper",
        "citation",
        "cite sources",
        "fact check",
        "investigate",
        "literature review",
        "statistics",
        "survey",
        "news",
        "look up",
        "search for",
        "find information",
        "find the latest",
        "sources",
    )

    if any(
        normalize_text(keyword) in text
        for keyword in research_keywords
    ) or text.startswith(" find "):
        return IntentDecision(
            intent="research",
            confidence=0.95,
            reason="Information retrieval or research intent detected."
        )

    # 3. Creative intent
    creative_keywords = (
        "write a story",
        "story",
        "poem",
        "brainstorm",
        "character",
        "worldbuilding",
        "creative writing",
        "concept design",
        "slogan",
        "name ideas",
        "dialogue",
        "fiction",
        "plot",
        "art direction",
        "design ideas",
    )

    if any(
        normalize_text(keyword) in text
        for keyword in creative_keywords
    ):
        return IntentDecision(
            intent="creative",
            confidence=0.95,
            reason="Creative generation intent detected."
        )

    # 4. Analysis intent
    analysis_keywords = (
        "analyze",
        "analyse",
        "explain",
        "break down",
        "evaluate",
        "reason",
        "reasoning",
        "calculate",
        "solve",
        "interpret",
        "compare",
        "comparison",
        "advantages",
        "disadvantages",
        "pros and cons",
        "versus",
        "difference between",
        "differences between",
        "assessment",
        "why does",
        "how does",
    )

    if any(
        normalize_text(keyword) in text
        for keyword in analysis_keywords
    ):
        return IntentDecision(
            intent="analysis",
            confidence=0.90,
            reason="Reasoning or problem-solving intent detected."
        )

    # 5. Default intent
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

    intent_to_agent = {
        "coding": "coding",
        "research": "research",
        "creative": "creative",
        "analysis": "analysis",
        "conversation": "chat",
        "ambiguous": "chat",
    }

    agent_name = intent_to_agent.get(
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

    intent_to_agent = {
        "coding": "coding",
        "research": "research",
        "creative": "creative",
        "analysis": "analysis",
        "conversation": "chat",
        "ambiguous": "chat",
    }
    
    # Ordinary conversations do not need LLM classification.
    if rule_decision.intent == "conversation":
        return AgentDecision(
            name="chat",
            reason=rule_decision.reason
        )

    # Clear rule-based decisions do not need another model call.
    if rule_decision.confidence >= 0.80:
        return AgentDecision(
            name=intent_to_agent.get(rule_decision.intent, "chat"),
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
            name=intent_to_agent.get(llm_decision.intent, "chat"),
            reason=f"LLM fallback: {llm_decision.reason}"
        )

    except Exception as error:
        # Preserve the rule-based decision if Ollama fails.
        return AgentDecision(
            name=intent_to_agent.get(rule_decision.intent, "chat"),
            reason=(
                f"{rule_decision.reason} "
                f"LLM fallback unavailable: {error}"
            )
        )

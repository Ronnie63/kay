
import json
import re
from dataclasses import dataclass
from pathlib import Path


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

def route_agent(messages: list[dict]) -> AgentDecision:
    """
    Select an agent using keywords loaded from JSON.

    - Does not call another AI model.
    - Uses only the latest user message.
    - Selects one agent based on keyword scores.
    - Uses JSON priority to resolve equal scores.
    - Falls back to chat when no keywords match.
    """

    raw_text = get_latest_user_message(messages)

    if not raw_text:
        return AgentDecision(
            name="chat",
            reason="No user message found."
        )

    text = normalize_text(raw_text)

    scores = {
        agent: 0
        for agent in PRIORITY
    }

    matched = {
        agent: []
        for agent in PRIORITY
    }

    for agent in PRIORITY:
        for keyword in KEYWORDS.get(agent, ()):
            normalized_keyword = normalize_text(keyword)

            if normalized_keyword in text:
                scores[agent] += 1
                matched[agent].append(keyword)

    best_agent = max(
        PRIORITY,
        key=lambda agent: scores[agent]
    )

    if scores[best_agent] == 0:
        return AgentDecision(
            name="chat",
            reason="General conversation."
        )

    return AgentDecision(
        name=best_agent,
        reason=", ".join(matched[best_agent][:3])
    )

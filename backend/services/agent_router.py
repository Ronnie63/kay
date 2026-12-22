
import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AgentDecision:
    name: str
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

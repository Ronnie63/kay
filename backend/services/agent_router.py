
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AgentDecision:
    name: str
    reason: str

AGENTS = {
    "chat": {
        "description": "Casual conversations and general questions."
    },
    "coding": {
        "description": "Programming, debugging, and technical implementation."
    },
    "research": {
        "description": "Research, fact-checking, sources, and comparisons."
    },
    "creative": {
        "description": "Creative writing, brainstorming, and conceptual design."
    },
    "analysis": {
        "description": "Reasoning, explanations, evaluation, and problem-solving."
    }
}

KEYWORDS = {
    "coding": (
        "debug",
        "debugging",
        "traceback",
        "exception",
        "python",
        "javascript",
        "typescript",
        "html",
        "css",
        "flutter",
        "dart",
        "fastapi",
        "sql",
        "database",
        "function",
        "class",
        "code",
        "coding",
        "programming",
        "implement",
        "refactor",
        "fix this",
        "error",
        "bug",
        "terminal",
        "command line",
        "git",
        "github",
        "ollama",
        "endpoint",
        "backend",
        "frontend",
        "script",
        "api"
    ),

    "research": (
        "search for",
        "research",
        "find sources",
        "latest information",
        "current information",
        "evidence",
        "academic paper",
        "research paper",
        "citation",
        "cite sources",
        "sources",
        "survey",
        "statistics",
        "fact check",
        "investigate",
        "literature review",
        "news",
        "look up",
        "compare sources"
    ),

    "creative": (
        "write a story",
        "story",
        "poem",
        "brainstorm",
        "character",
        "worldbuilding",
        "creative writing",
        "creative",
        "concept design",
        "slogan",
        "name ideas",
        "dialogue",
        "fiction",
        "plot",
        "art direction",
        "design ideas"
    ),

    "analysis": (
        "analyze",
        "analyse",
        "analysis",
        "explain",
        "break down",
        "evaluate",
        "reason",
        "reasoning",
        "calculate",
        "solve",
        "interpret",
        "decision",
        "step by step",

        # Comparisons and evaluations
        "compare",
        "comparison",
        "compare options",
        "compare the advantages",
        "advantages",
        "disadvantages",
        "advantages and disadvantages",
        "pros and cons",
        "pros",
        "cons",
        "versus",
        "vs",
        "trade off",
        "trade offs",
        "tradeoff",
        "tradeoffs",
        "difference between",
        "differences between",

        # Conclusions and assessments
        "assessment",
        "weigh the options",
        "practical conclusion",
        "conclusion",
        "why does",
        "how does"
    )
}


# Used only to resolve equal scores.
# Existing agent priority is preserved.
PRIORITY = (
    "coding",
    "research",
    "creative",
    "analysis"
)


def normalize_text(text: str) -> str:
    """
    Normalize text so punctuation and capitalization
    do not interfere with keyword matching.
    """

    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)

    return f" {text.strip()} "


def get_latest_user_message(messages: list[dict]) -> str:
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
    Lightweight keyword router.

    - Does not call another AI model.
    - Uses only the latest user message.
    - Selects one agent.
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

    for agent, keywords in KEYWORDS.items():
        for keyword in keywords:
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
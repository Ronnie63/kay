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
        "error", "bug",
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
        "analysis", 
        "explain", 
        "break down",
        "evaluate", 
        "pros and cons", 
        "reason",
        "calculate", 
        "solve", 
        "interpret", 
        "decision",
        "trade-off", 
        "why does", 
        "how does",
        "step by step", 
        "compare options", 
        "compare",
        "comparison", 
        "advantages and disadvantages",
        "pros and cons",
        "trade-offs",
        "tradeoffs",
        "evaluate",
        "evaluate the differences",
    )
}


# Used only to resolve equal scores.
PRIORITY = (
    "coding",
    "research",
    "creative",
    "analysis"
)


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

    It does not call another AI model.
    It selects one agent using the latest user message.
    """

    text = get_latest_user_message(messages).lower()

    if not text:
        return AgentDecision(
            name="chat",
            reason="No user message found."
        )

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
            if keyword in text:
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
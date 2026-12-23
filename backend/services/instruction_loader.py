from pathlib import Path
from threading import RLock

from backend.config import ROOT_DIR


AGENTS_DIR = ROOT_DIR / "agents"

AGENT_FILES = {
    "chat": "chat/INSTRUCTIONS.md",
    "coding": "coding/INSTRUCTIONS.md",
    "research": "research/INSTRUCTIONS.md",
    "creative": "creative/INSTRUCTIONS.md",
    "analysis": "analysis/INSTRUCTIONS.md"
}

CORE_FILE = "core/SYSTEM.md"
PERSONALITY_FILE = "core/PERSONALITY.md"

_cache = {}
_cache_lock = RLock()


class InstructionLoadError(Exception):
    pass


def _read_cached(relative_path: str) -> str:
    path = AGENTS_DIR / relative_path

    if not path.is_file():
        raise InstructionLoadError(
            f"Agent instruction file not found: {path}"
        )

    try:
        modified = path.stat().st_mtime_ns

        with _cache_lock:
            cached = _cache.get(relative_path)

            if cached and cached["modified"] == modified:
                return cached["content"]

            content = path.read_text(
                encoding="utf-8"
            ).strip()

            if not content:
                raise InstructionLoadError(
                    f"Agent instruction file is empty: {path}"
                )

            _cache[relative_path] = {
                "modified": modified,
                "content": content
            }

            return content

    except OSError as error:
        raise InstructionLoadError(
            f"Could not read {path}: {error}"
        ) from error


def load_agent_instructions(agent_name: str) -> str:
    """
    Loads shared core instructions, personality, and only the selected
    agent's instructions.
    """

    if agent_name not in AGENT_FILES:
        agent_name = "chat"

    core = _read_cached(CORE_FILE)
    personality = _read_cached(PERSONALITY_FILE)
    agent = _read_cached(AGENT_FILES[agent_name])

    return (
        f"{core}\n\n"
        f"{personality}\n\n"
        f"--- ACTIVE AGENT: {agent_name.upper()} ---\n\n"
        f"{agent}"
    )


def clear_instruction_cache():
    """
    Optional utility for manually clearing cached instructions.
    """

    with _cache_lock:
        _cache.clear()
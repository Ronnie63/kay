# KAY AGENT DIRECTORY

Kay uses a lightweight backend router to select one specialized agent
for each incoming request.

## Available agents

| Agent | Responsibility |
|---|---|
| chat | Casual conversation and general questions |
| coding | Programming and technical implementation |
| research | Research and evidence-based investigation |
| creative | Creative writing and conceptual design |
| analysis | Reasoning and problem-solving |

## Routing behavior

1. The backend examines the latest user message.
2. The router selects the most relevant agent.
3. The instruction loader reads core instructions.
4. The loader reads only the selected agent's instructions.
5. The backend sends the instructions and conversation to Ollama.

## Important rules

- Rule-based routing runs first; clear matches need no model call. Uncertain matches may use an Ollama classification fallback.
- Only one specialized agent is selected per request.
- Chat is the default when no specialized category matches.
- Instructions are cached in backend memory.
- Modified instruction files are automatically reloaded.
- Personality is loaded from `agents/core/PERSONALITY.md` by the instruction loader and included with the agent instructions.
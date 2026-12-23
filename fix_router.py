p = "backend/services/agent_router.py"
s = open(p).read()
s = s.replace('\\"', '"')
const_block = '''# Coding-specific matching rules, derived once from configuration.
CODING_ACTIONS = tuple(AGENTS.get("coding", {}).get("actions", []))
CODING_CONTEXTS = tuple(AGENTS.get("coding", {}).get("contexts", []))
CODING_VERBS = tuple(AGENTS.get("coding", {}).get("verbs", []))


'''
s = s.replace(const_block, "")
marker = "def detect_intent(messages: list[dict]) -> IntentDecision:"
assert marker in s
s = s.replace(marker, const_block + marker, 1)
open(p, "w").write(s)
print("done")
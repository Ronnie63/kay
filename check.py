import re
with open('backend/services/agent_router.py', 'r') as f:
    content = f.read()

print('=== KEYWORDS references ===')
for i, line in enumerate(content.split('\n'), 1):
    if 'KEYWORDS' in line:
        print(f'{i}: {line.strip()}')

print()
print('=== "find" special case ===')
for i, line in enumerate(content.split('\n'), 1):
    if 'find' in line.lower():
        print(f'{i}: {line.strip()}')
import re
from skills_db import skills_db

skill_map = {"ml": "machine learning", "js": "javascript", "nodejs": "node.js"}

def extract_skills(text):
    text = text.lower()
    found = set()
    for skill in skills_db:
        pattern = r"(?<![a-z0-9.])" + re.escape(skill) + r"(?![a-z0-9+#])"
        if re.search(pattern, text):
            found.add(skill_map.get(skill, skill))
    return list(found)
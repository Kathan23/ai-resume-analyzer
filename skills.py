import spacy
from skills_db import skills_db

nlp = spacy.load("en_core_web_sm")

skill_map = {
    "ml": "machine learning",
    "js": "javascript",
    "nodejs": "node.js"
}

def extract_skills(text):
    text = text.lower()
    doc = nlp(text)

    extracted = set()

    for skill in skills_db:
        if skill in text:
            extracted.add(skill)

    tokens = [token.text for token in doc]
    for token in tokens:
        if token in skills_db:
            extracted.add(token)

    normalized = [skill_map.get(s, s) for s in extracted]

    return list(set(normalized))
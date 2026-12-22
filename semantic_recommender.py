import os
import re
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-MiniLM-L6-v2')

CSV_PATH = "IT_Job_Roles_Skills.csv"
EMB_PATH = "job_embeddings.pt"

df = pd.read_csv(CSV_PATH, encoding="latin1")

job_data = []
job_texts = []

for _, row in df.iterrows():
    job_title = str(row["Job Title"])
    job_desc = str(row["Job Description"])
    job_skills = [
        s.strip().lower()
        for s in re.split(r"[,()]", str(row["Skills"]))
        if len(s.strip()) > 1
    ]
    job_data.append((job_title, job_skills, job_desc))
    job_texts.append(job_title + " " + job_desc + " " + " ".join(job_skills))

if os.path.exists(EMB_PATH):
    job_embeddings = torch.load(EMB_PATH)
else:
    job_embeddings = model.encode(job_texts, convert_to_tensor=True)
    torch.save(job_embeddings, EMB_PATH)


def get_label(score):
    if score > 0.5:
        return "🔥 Strong Match"
    elif score > 0.35:
        return "✅ Good Match"
    else:
        return "⚠️ Moderate Match"


def recommend_jobs_semantic(resume_text, resume_skills):
    resume_embedding = model.encode(resume_text, convert_to_tensor=True)
    scores = util.cos_sim(resume_embedding, job_embeddings)[0]

    results = []
    for i, score in enumerate(scores):
        job_title, job_skills, job_desc = job_data[i]
        matched = list(set(job_skills) & set(resume_skills))
        missing = list(set(job_skills) - set(resume_skills))[:4]
        relevance = score.item()
        reason = (
            f"This role aligns with your experience in {', '.join(matched[:3])}"
            if matched else "Recommended based on overall profile similarity"
        )
        results.append((job_title, relevance, get_label(relevance),
                        matched, missing, reason, job_desc[:180]))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:5]
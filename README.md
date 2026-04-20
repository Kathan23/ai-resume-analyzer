# AI Resume Analyzer & Job Recommender 

A web application that analyzes resumes and recommends relevant job roles using NLP and semantic similarity.

---

## Features

* Extracts skills from PDF resumes
* Semantic job matching using Sentence Transformers
* Relevance score with confidence label (Strong / Good / Moderate)
* Matched vs Missing skills (skill gap analysis)
* Explainable output: “Why this job”
* Resume preview interface

---

## Tech Stack

* Python
* Flask
* NLP (custom skill extraction)
* Sentence Transformers (all-MiniLM-L6-v2)
* Pandas, PyTorch

---

## How it works

1. Extract text from uploaded resume (PDF)
2. Identify skills using keyword-based extraction
3. Convert resume and job descriptions into embeddings
4. Compute cosine similarity between resume and jobs
5. Rank and display top job matches with explanations

---

## Project Structure

app.py
semantic_recommender.py
parser.py
skills.py
templates/
uploads/
IT_Job_Roles_Skills.csv
requirements.txt

---

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

Open in browser:
http://127.0.0.1:5000

---

## Deployment Notes

Make sure Flask runs using environment port:

```python
import os
port = int(os.environ.get("PORT", 10000))
app.run(host="0.0.0.0", port=port)
```

⚠️ First request may be slow due to model loading.

---

## Future Improvements

* Improve dataset quality for better recommendations
* Add OCR support for image-based resumes
* Fine-tune model for domain-specific roles
* Add user authentication and history

---

## Key Highlight

This project goes beyond keyword matching by using **semantic similarity**, allowing it to understand context and recommend more relevant job roles.

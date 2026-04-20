from flask import Flask, render_template, request
from parser import extract_text
from skills import extract_skills
from semantic_recommender import recommend_jobs_semantic
import os

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    skills = []
    jobs = []
    text_preview = ""

    if request.method == "POST":
        file = request.files.get("resume")

        if file and file.filename != "":
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)

            text = extract_text(path)
            text = text[:3000]

            text_preview = text[:600]

            skills = extract_skills(text)

            jobs = recommend_jobs_semantic(text, skills)

    return render_template(
        "index.html",
        skills=skills,
        jobs=jobs,
        text_preview=text_preview
    )


if __name__ == "__main__":
    app.run(debug=False)
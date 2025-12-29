from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="AI Mock Interview Prototype")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],            # Allows specific origins
    allow_credentials=True,           # Allows cookies/auth headers
    allow_methods=["*"],              # Allows all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],              # Allows all headers
)

# Load interview data
with open("data/interview_data.json", "r") as f:
    INTERVIEW_DATA = json.load(f)

# Request Models
class QuestionRequest(BaseModel):
    role: str

class AnswerRequest(BaseModel):
    role: str
    answer: str

# Generate Interview Question
@app.post("/generate-question")
def generate_question(request: QuestionRequest):
    role = request.role
    if role not in INTERVIEW_DATA:
        return {"error": "Role not supported"}
    
    return {
        "role": role,
        "question": INTERVIEW_DATA[role]["question"]
    }

# Evaluate Answer
@app.post("/evaluate-answer")
def evaluate_answer(request: AnswerRequest):
    role = request.role
    user_answer = request.answer.lower()

    data = INTERVIEW_DATA.get(role)
    if not data:
        return {"error": "Role not supported"}

    ideal_answer = data["ideal_answer"]
    keywords = data["keywords"]
    required_skills = data["required_skills"]

    # Keyword Coverage
    matched_keywords = [kw for kw in keywords if kw.lower() in user_answer]
    keyword_score = (len(matched_keywords) / len(keywords)) * 100

    # Semantic Similarity
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([user_answer, ideal_answer])
    similarity_score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0] * 100

    # Structure Score
    structure_score = min(len(user_answer.split()) / 50, 1.0) * 100

    # Final Interview Score
    final_score = (
        0.5 * similarity_score +
        0.3 * keyword_score +
        0.2 * structure_score
    )

    # 🔍 Skill Gap Analysis
    detected_skills = []
    missing_skills = []

    for skill in required_skills:
        if skill.lower().split()[0] in user_answer:
            detected_skills.append(skill)
        else:
            missing_skills.append(skill)

    # 🗺 Personalized Roadmap
    roadmap = []
    for i, skill in enumerate(missing_skills[:3]):
        roadmap.append(f"Week {i+1}: Learn and practice {skill}")

    # Explanation
    explanation = {
        "positive": [],
        "negative": []
    }

    if keyword_score >= 60:
        explanation["positive"].append("Covered key technical concepts")
    else:
        explanation["negative"].append("Missing important technical keywords")

    if similarity_score >= 60:
        explanation["positive"].append("Answer aligns well with expected concepts")
    else:
        explanation["negative"].append("Conceptual clarity needs improvement")

    return {
        "interview_score": round(final_score, 2),
        "keyword_score": round(keyword_score, 2),
        "similarity_score": round(similarity_score, 2),
        "matched_keywords": matched_keywords,
        "detected_skills": detected_skills,
        "missing_skills": missing_skills,
        "learning_roadmap": roadmap,
        "explanation": explanation
    }


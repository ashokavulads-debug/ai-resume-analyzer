import re
import spacy
from PyPDF2 import PdfReader

nlp = spacy.load("en_core_web_sm")

def extract_text_from_pdf(file):
    text = ""
    reader = PdfReader(file)

    for page in reader.pages:
        try:
            page_text = page.extract_text()
            if page_text:
                # 🔥 Remove invalid unicode characters safely
                page_text = page_text.encode("utf-8", errors="ignore").decode("utf-8")
                text += page_text + " "
        except Exception:
            continue  # skip broken pages safely

    return text


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def calculate_match_score(resume_text, jd_text, role_skills):
    resume_doc = nlp(resume_text)
    resume_tokens = set(token.text for token in resume_doc)

    matched = [skill for skill in role_skills if skill in resume_tokens]
    missing = [skill for skill in role_skills if skill not in resume_tokens]

    score = round((len(matched) / len(role_skills)) * 100, 2) if role_skills else 0

    return score, matched, missing

import streamlit as st
import re
import spacy
import pdfplumber
import matplotlib.pyplot as plt
import numpy as np

from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

# ---------------- LOAD NLP ----------------
nlp = spacy.load("en_core_web_sm")

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="centered"
)

# ---------------- CSS ----------------
st.markdown("""
<style>
.title {text-align:center;font-size:40px;font-weight:bold;color:#2b50ff;}
.subtitle {text-align:center;color:gray;margin-bottom:25px;}
.card {
    background:white;padding:20px;border-radius:15px;
    box-shadow:0 4px 15px rgba(0,0,0,0.1);margin-top:20px;
}
.skill {background:#eef2ff;padding:8px;border-radius:8px;margin:5px 0;}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<div class="title">📄 AI Resume Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">ATS-style keyword + semantic resume matching</div>', unsafe_allow_html=True)

# ---------------- JOB ROLES ----------------
JOB_ROLES = {
    "Data Analyst": ["python","sql","excel","power bi","tableau","statistics","pandas","numpy"],
    "Data Scientist": ["python","machine learning","deep learning","statistics","pandas","numpy","nlp"],
    "Python Developer": ["python","oops","flask","django","sql","git","api"],
    "Java Developer": ["java","oops","spring","spring boot","sql","microservices"],
    "Web Developer": ["html","css","javascript","react","bootstrap","nodejs"],
    "AI / ML Engineer": ["python","machine learning","deep learning","tensorflow","pytorch"],
    "Business Analyst": ["excel","sql","power bi","tableau","business analysis"]
}

# ---------------- FUNCTIONS ----------------
def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t.encode("utf-8", errors="ignore").decode("utf-8")
    return text

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text)

def keyword_match(text, skills):
    matched = [s for s in skills if s in text]
    missing = [s for s in skills if s not in text]
    score = round((len(matched) / len(skills)) * 100, 2)
    return score, matched, missing

def semantic_match(text, skills):
    resume_doc = nlp(text)
    total = 0
    for skill in skills:
        total += resume_doc.similarity(nlp(skill))
    return round((total / len(skills)) * 100, 2)

def resume_tips(missing, role):
    tips = []
    if missing:
        tips.append(f"Add projects or experience for: {', '.join(missing[:4])}")
    if role in ["Data Analyst","Data Scientist"]:
        tips.append("Mention dashboards, datasets & business insights")
    if role in ["Python Developer","AI / ML Engineer"]:
        tips.append("Add GitHub projects, APIs & deployment details")
    tips.append("Quantify impact (e.g., improved accuracy by 20%)")
    return tips

def radar_chart(skills, matched):
    values = [1 if s in matched else 0 for s in skills]
    values += values[:1]
    angles = np.linspace(0, 2*np.pi, len(skills)+1)

    fig = plt.figure()
    ax = plt.subplot(111, polar=True)
    ax.plot(angles, values)
    ax.fill(angles, values, alpha=0.3)
    ax.set_thetagrids(angles[:-1]*180/np.pi, skills)
    ax.set_yticklabels([])
    ax.set_title("Skill Coverage Radar", pad=20)
    st.pyplot(fig)

def generate_pdf(score, matched, missing, tips):
    path = "resume_analysis_report.pdf"
    doc = SimpleDocTemplate(path, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("<b>AI Resume Analysis Report</b>", styles["Title"]))
    story.append(Paragraph(f"<b>Final Match Score:</b> {score}%", styles["Normal"]))

    story.append(Paragraph("<b>Matched Skills</b>", styles["Heading2"]))
    for s in matched:
        story.append(Paragraph(f"- {s}", styles["Normal"]))

    story.append(Paragraph("<b>Missing Skills</b>", styles["Heading2"]))
    for s in missing:
        story.append(Paragraph(f"- {s}", styles["Normal"]))

    story.append(Paragraph("<b>Improvement Tips</b>", styles["Heading2"]))
    for t in tips:
        story.append(Paragraph(f"- {t}", styles["Normal"]))

    doc.build(story)
    return path

# ---------------- INPUT ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
role = st.selectbox("🎯 Select Job Role", JOB_ROLES.keys())
resume = st.file_uploader("📤 Upload Resume (PDF)", type=["pdf"])
st.markdown('</div>', unsafe_allow_html=True)

# ---------------- ANALYZE ----------------
if st.button("🔍 Analyze Resume"):
    if resume:
        with st.spinner("Analyzing resume..."):
            text = clean_text(extract_text_from_pdf(resume))

            key_score, matched, missing = keyword_match(text, JOB_ROLES[role])
            sem_score = semantic_match(text, JOB_ROLES[role])
            final_score = round((key_score + sem_score) / 2, 2)

            tips = resume_tips(missing, role)

        st.markdown('<div class="card">', unsafe_allow_html=True)

        st.subheader("📊 Final Match Score")
        st.progress(final_score / 100)
        st.metric("Resume Match %", f"{final_score}%")
        st.caption(f"Keyword Match: {key_score}% | Semantic Match: {sem_score}%")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("✅ Matched Skills")
            for s in matched:
                st.markdown(f"<div class='skill'>✔ {s}</div>", unsafe_allow_html=True)

        with col2:
            st.subheader("❌ Missing Skills")
            for s in missing:
                st.markdown(f"<div class='skill'>✘ {s}</div>", unsafe_allow_html=True)

        st.subheader("📈 Skill Radar")
        radar_chart(JOB_ROLES[role], matched)

        st.subheader("🛠 Resume Improvement Tips")
        for tip in tips:
            st.info(f"💡 {tip}")

        pdf = generate_pdf(final_score, matched, missing, tips)
        with open(pdf, "rb") as f:
            st.download_button(
                "📄 Download Resume Report (PDF)",
                f,
                file_name="resume_analysis_report.pdf",
                mime="application/pdf"
            )

        st.markdown('</div>', unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown("""
<hr>
<p style="text-align:center;color:gray;">
Built with ❤️ using Python, NLP & Streamlit<br>
© Ashok Avula
</p>
""", unsafe_allow_html=True)

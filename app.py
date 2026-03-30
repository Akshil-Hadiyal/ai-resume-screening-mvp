# app.py
import streamlit as st
import pdfplumber
import docx
import json
import re
from sentence_transformers import SentenceTransformer, util


st.set_page_config(page_title="AI Resume Screening MVP", layout="wide")
st.title("AI Resume Screening — MVP")

# Load skills
with open("skills.json", "r", encoding="utf-8") as f:
    SKILLS = json.load(f)

def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for p in pdf.pages:
            page_text = p.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

def extract_text_from_docx(file):
    doc = docx.Document(file)
    return "\n".join(p.text for p in doc.paragraphs)

def extract_text(uploaded_file):
    if uploaded_file.type == "application/pdf":
        return extract_text_from_pdf(uploaded_file)
    else:
        return extract_text_from_docx(uploaded_file)

def normalize(text):
    return re.sub(r'[^a-z0-9\s]', ' ', text.lower())

def extract_skills(text):
    text_low = normalize(text)
    found = [s for s in SKILLS if s.lower() in text_low]
    return sorted(set(found))

def jd_skills_from_text(jd_text):
    return extract_skills(jd_text)

def keyword_score(resume_text, jd_text):
    r_skills = set(extract_skills(resume_text))
    jd_skills = set(jd_skills_from_text(jd_text))
    if not jd_skills:
        return 0.0, list(r_skills), list(jd_skills)
    overlap = r_skills.intersection(jd_skills)
    score = len(overlap) / len(jd_skills) * 100
    return round(score, 1), sorted(list(overlap)), sorted(list(jd_skills - r_skills))

# UI layout
col1, col2 = st.columns([1, 1])

with col1:
    uploaded = st.file_uploader("Upload resume (PDF or DOCX)", type=["pdf", "docx"])
    st.markdown("**Or** use sample resumes in `sample_resumes/` folder.")
    jd_text = st.text_area("Paste Job Description here", height=220)

with col2:
    st.markdown("**Options**")
    use_semantic = st.checkbox("Use semantic matching (optional, slower)")
    if use_semantic:
        st.info("Semantic model will load when you run scoring (may take ~10s).")

if st.button("Run screening"):
    if not uploaded and not jd_text.strip():
        st.error("Upload a resume and paste a job description.")
    else:
        resume_text = ""
        if uploaded:
            resume_text = extract_text(uploaded)
        else:
            st.warning("No file uploaded; using sample text area is recommended.")
        st.subheader("Parsed resume preview")
        st.text(resume_text[:1500] or "No resume text extracted.")

        kscore, matched, missing = keyword_score(resume_text, jd_text)
        st.metric("Keyword match score", f"{kscore}%")
        st.write("**Matched skills:**", matched)
        st.write("**Missing JD skills:**", missing)

        if use_semantic and jd_text.strip() and resume_text.strip():
            with st.spinner("Computing semantic similarity..."):
                model = SentenceTransformer('all-MiniLM-L6-v2')
                emb_resume = model.encode(resume_text, convert_to_tensor=True)
                emb_jd = model.encode(jd_text, convert_to_tensor=True)
                sim = util.cos_sim(emb_resume, emb_jd).item()
                st.metric("Semantic similarity (0-1)", f"{sim:.3f}")
                final = round(0.7 * kscore + 0.3 * (sim * 100), 1)
                st.success(f"Combined final score: {final}%")

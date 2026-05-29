import streamlit as st
import pandas as pd
import pdfplumber
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="ResumeAI - HR Screener", page_icon="👔", layout="wide")

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .stApp { background-color: #f8fafc; }
    .stButton>button { width: 100%; border-radius: 8px; height: 3em; background-color: #2563EB; color: white; font-weight: bold;}
    .stButton>button:hover { background-color: #1d4ed8; color: white; }
    </style>
    """, unsafe_allow_html=True)

# --- HELPER FUNCTIONS ---
def extract_text_from_pdf(uploaded_file):
    text = ""
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                text += (page.extract_text() or "") + "\n"
    except Exception as e:
        st.error(f"Error reading {uploaded_file.name}: {e}")
    return text

def extract_keywords(text):
    # Simple logic to find unique words (tokens)
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    return set(words)

def rank_resumes(job_description, resumes):
    documents = [job_description] + resumes
    # Fixed: Added sublinear_tf for better scaling with short resume texts
    tfidf_vectorizer = TfidfVectorizer(stop_words='english', sublinear_tf=True)
    tfidf_matrix = tfidf_vectorizer.fit_transform(documents)
    similarity_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    return similarity_scores

# --- MAIN APP UI ---
st.title("👔 ResumeAI: Intelligent Screening")
st.markdown("### Corporate HR Analytics Dashboard")
st.markdown("---")

col1, col2 = st.columns([1, 1.5], gap="large")

with col1:
    st.subheader("1. Job Configuration")
    job_description = st.text_area("Paste Job Description:", height=200, 
                                   placeholder="Paste the job requirements here...")
    
    st.markdown("#### Candidate Resume")
    tab1, tab2 = st.tabs(["📂 Upload PDF", "📝 Paste Text"])
    
    resume_texts = []
    resume_names = []
    
    with tab1:
        uploaded_files = st.file_uploader("Upload Resumes (PDF)", type=["pdf"], accept_multiple_files=True)
    
    with tab2:
        pasted_text = st.text_area("Or Paste Resume Text Here:", height=200)

with col2:
    st.subheader("2. Screening Results")
    
    if st.button("🚀 Run Analysis"):
        if job_description:
            # 1. INPUT HANDLING
            if uploaded_files:
                for file in uploaded_files:
                    text = extract_text_from_pdf(file)
                    if text.strip():
                        resume_texts.append(text)
                        resume_names.append(file.name)
            
            if pasted_text:
                resume_texts.append(pasted_text)
                resume_names.append("Manual Entry Candidate")
            
            # 2. ANALYSIS
            if resume_texts:
                scores = rank_resumes(job_description, resume_texts)
                
                results = pd.DataFrame({"Candidate Name": resume_names, "Match Score": scores, "RawText": resume_texts})
                results = results.sort_values(by="Match Score", ascending=False)
                results["Display Score"] = results["Match Score"].apply(lambda x: f"{round(x*100, 1)}%")
                
                st.success("✅ Analysis Complete")
                st.dataframe(results[["Candidate Name", "Display Score"]], use_container_width=True)
                
                # --- KEYWORD GAP (Fixed to compare with the TOP candidate) ---
                top_candidate_text = results.iloc[0]["RawText"]
                job_keywords = extract_keywords(job_description)
                top_resume_keywords = extract_keywords(top_candidate_text)
                
                stop_words = {'and', 'the', 'for', 'with', 'you', 'are', 'this', 'that', 'will', 'have', 'from', 'requirements', 'responsibilities'}
                missing_keywords = [w for w in (job_keywords - top_resume_keywords) if w not in stop_words]
                
                if missing_keywords:
                    st.warning(f"⚠️ **Gap Analysis for {results.iloc[0]['Candidate Name']}:**")
                    st.write(", ".join(missing_keywords[:10]))
                
                # --- DOWNLOAD BUTTON ---
                csv = results[["Candidate Name", "Display Score"]].to_csv(index=False).encode('utf-8-sig')
                st.download_button(label="💾 Download Report", data=csv, file_name='hr_report.csv', mime='text/csv')
            else:
                st.error("No resume content found.")
        else:
            st.warning("⚠️ Please paste a Job Description first.")
            
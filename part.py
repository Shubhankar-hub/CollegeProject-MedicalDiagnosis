import streamlit as st
import numpy as np
import pandas as pd
import pickle
import easyocr
import google.generativeai as genai
from PIL import Image
import cv2
import fitz  # PyMuPDF
from dotenv import load_dotenv
import os

# ============================================================
# GLOBAL CONFIG
# ============================================================

st.set_page_config(
    page_title="Medical Assistant Suite",
    page_icon="🧬",
    layout="wide"
)

load_dotenv()

API_KEY = st.secrets["GEMINI_API_KEY"]
genai.configure(api_key=API_KEY)

# Gemini model
gemini_model = genai.GenerativeModel("gemini-2.0-flash")

# OCR reader (heavy -> create once)
reader = easyocr.Reader(['en'])

# ============================================================
# PART 1: LAB REPORT ANALYZER HELPERS
# ============================================================

def extract_text_from_pdf(pdf_file):
    pdf_bytes = pdf_file.getvalue()
    pdf = fitz.open(stream=pdf_bytes, filetype="pdf")

    all_text = []

    for page in pdf:
        pix = page.get_pixmap(dpi=150)
        img_bytes = pix.tobytes("png")

        img_array = np.frombuffer(img_bytes, np.uint8)
        img_np = cv2.imdecode(img_array, 1)

        result = reader.readtext(img_np, detail=0)
        all_text.append("\n".join(result))

    return "\n\n".join(all_text)


def extract_text_from_image(image):
    img_array = np.array(image)
    result = reader.readtext(img_array, detail=0)
    return "\n".join(result)


def diagnose_text(report_text: str) -> str:
    prompt = f"""
    You are a highly accurate medical analysis system specializing in interpreting lab reports.
    Your objective is to give the **best possible medical summary**, with clarity, correctness, and clinical relevance.
    You must avoid unnecessary storytelling, emotional tone, or extra disclaimers.

    🔍 **RULES FOR OUTPUT**
    - Be medically precise, concise, and easy to understand.
    - Do NOT add extra paragraphs outside the required format.
    - Keep every section balanced: not too long, not too short.
    - Do NOT repeat values from the report unless necessary.
    - Do NOT add warnings like “consult a doctor” unless the values truly indicate risk.
    - Focus ONLY on what the lab report logically indicates.
    - If values are normal → clearly say NORMAL, but still give useful health advice.
    - If values are abnormal → explain the *most likely medical meaning*.

    ## 🩺 Disease / Condition
    - Name
    - 2–3 line explanation

    ## ⚠️ Precautions
    - 4 practical safety steps

    ## 🍎 Diet Plan
    - Foods to eat
    - Foods to avoid
    - Daily nutrition guide

    ## 🏃 Exercise Plan
    - 3 exercises (with duration & weekly frequency)

    Lab Report:
    {report_text}
    """

    response = gemini_model.generate_content(prompt)
    return response.text


# ============================================================
# PART 2: SYMPTOM-BASED RECOMMENDER HELPERS
# ============================================================

@st.cache_resource
def load_model_and_encoder():
    model = pickle.load(open("model.pkl", "rb"))              # RandomForestClassifier
    le = pickle.load(open("label_encoder.pkl", "rb"))         # LabelEncoder for prognosis
    symptom_list = pickle.load(open("symptoms.pkl", "rb"))    # list of symptom column names
    return model, le, symptom_list


@st.cache_data
def load_metadata():
    description = pd.read_csv("description.csv")
    medications = pd.read_csv("medications.csv")
    diets = pd.read_csv("diets.csv")
    lifestyle = pd.read_csv("lifestyle.csv")
    return description, medications, diets, lifestyle


# Load model & data once
model, le, symptom_list = load_model_and_encoder()
description, medications, diets, lifestyle = load_metadata()

# Build mapping symptom -> index
symptoms_dict = {symptom: idx for idx, symptom in enumerate(symptom_list)}


def helper(dis):
    """
    Given a disease name, return:
    - description text
    - list of medications
    - list of diets
    - list of lifestyle changes
    """
    # Description
    desc_series = description[description["Disease"] == dis]["Description"]
    desc = " ".join(desc_series.astype(str).tolist())

    # Medications
    med = medications[medications["Disease"] == dis]["Medication"].tolist()

    # Diets
    die = diets[diets["Disease"] == dis]["Diet"].tolist()

    # Lifestyle changes
    life_df = lifestyle[lifestyle["Disease"] == dis]
    lifestyle_changes = []
    if not life_df.empty:
        row = life_df.iloc[0]
        for col in life_df.columns:
            if col != "Disease":
                val = str(row[col]).strip()
                if val and val.lower() != "nan":
                    lifestyle_changes.append(val)

    return desc, med, die, lifestyle_changes


def get_top_predictions(patient_symptoms, k=3, min_prob=0.10):
    """
    patient_symptoms: list of symptom strings, e.g. ['headache', 'fatigue']
    Returns: list of (disease_name, probability) tuples
    """
    # Build input vector
    input_vector = np.zeros(len(symptoms_dict), dtype=int)
    for s in patient_symptoms:
        s_clean = s.strip()
        if s_clean in symptoms_dict:
            input_vector[symptoms_dict[s_clean]] = 1
        else:
            print(f"⚠️ Unknown symptom ignored: {s_clean}")

    # DataFrame to keep feature names consistent
    input_df = pd.DataFrame([input_vector], columns=symptom_list)

    proba = model.predict_proba(input_df)[0]
    sorted_idx = np.argsort(proba)[::-1]

    results = []
    for idx in sorted_idx:
        if len(results) >= k:
            break
        if proba[idx] < min_prob:
            continue
        disease_name = le.inverse_transform([idx])[0]
        results.append((disease_name, float(proba[idx])))

    return results


# ============================================================
# PAGE 1: LAB REPORT ANALYZER UI
# ============================================================

def lab_report_analyzer_page():
    st.markdown("""
        <style>
            .main {
                background: #f4f9ff;
            }
            .title-box {
                padding: 20px;
                border-radius: 15px;
                background: linear-gradient(120deg, #0077ff, #00c6ff);
                color: white;
                text-align: center;
                margin-bottom: 25px;
            }
            .upload-box {
                background: white;
                padding: 20px;
                border-radius: 15px;
                box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
            }
            .result-box {
                background: white;
                padding: 20px;
                border-radius: 15px;
                box-shadow: 0px 4px 15px rgba(0,0,0,0.15);
                margin-top: 20px;
            }
            .stButton button {
                border-radius: 10px;
                background-color: #0077ff;
                color: white;
                font-size: 18px;
                padding: 10px 18px;
            }
            .stButton button:hover {
                background-color: #005fcc;
            }
        </style>
    """, unsafe_allow_html=True)

    st.markdown(
        "<div class='title-box'><h1>🧪 Medical Report Analyzer</h1>"
        "<p>Upload a lab report (Image or PDF) to get diagnosis, precautions, diet & exercise plan.</p></div>",
        unsafe_allow_html=True
    )

    st.markdown("<div class='upload-box'>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader("📁 Choose Lab Report (Image or PDF)", type=["png", "jpg", "jpeg", "pdf"])

    diagnosis = None

    if uploaded_file:
        file_type = uploaded_file.type

        if file_type == "application/pdf":
            st.write("📄 **PDF detected**")

            if st.button("🔍 Analyze Report"):
                with st.spinner("Extracting text from PDF..."):
                    text = extract_text_from_pdf(uploaded_file)

                with st.spinner("Generating medical diagnosis..."):
                    diagnosis = diagnose_text(text)

        else:
            # IMAGE
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Report", use_container_width=True)

            if st.button("🔍 Analyze Report"):
                with st.spinner("Extracting text..."):
                    text = extract_text_from_image(image)

                with st.spinner("Generating medical diagnosis..."):
                    diagnosis = diagnose_text(text)

        st.markdown("</div>", unsafe_allow_html=True)

        if diagnosis:
            st.markdown("<div class='result-box'>", unsafe_allow_html=True)

            st.subheader("🩺 Diagnosis Result")
            st.markdown(diagnosis)

            st.download_button(
                label="⬇ Download Diagnosis",
                data=diagnosis,
                file_name="diagnosis.txt",
                mime="text/plain"
            )

            st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.markdown("</div>", unsafe_allow_html=True)
        st.info("⬆ Upload a lab report to begin.")


# ============================================================
# PAGE 2: SYMPTOM-BASED RECOMMENDER UI
# ============================================================

def symptom_recommender_page():
    st.title("🩺 Medical Recommender System")
    st.write(
        "Select your symptoms to view possible conditions and get "
        "**description, lifestyle changes, medications, and diet guidance**."
    )
    st.warning(
        "⚠️ This tool is for **educational purposes only** and is **not** a substitute for professional medical advice."
    )

    # Sidebar controls (under the global navigation)
    st.sidebar.header("Recommender Settings")
    top_k = st.sidebar.slider("Number of top conditions to show", 1, 5, 3)
    min_prob = st.sidebar.slider("Minimum probability threshold", 0.0, 0.5, 0.15, 0.01)
    confidence_cutoff = st.sidebar.slider("Minimum confidence for detailed view", 0.0, 1.0, 0.30, 0.05)

    st.sidebar.markdown("---")
    st.sidebar.info("Tip: Select at least 3–5 symptoms for more reliable suggestions.")

    # Main symptom selection
    selected_symptoms = st.multiselect(
        "Select your symptoms:",
        options=symptom_list,
        help="Start typing to quickly search symptoms."
    )

    if st.button("Get Recommendations"):
        if len(selected_symptoms) < 3:
            st.warning("Please select at least **3 symptoms** for better predictions.")
        else:
            top_preds = get_top_predictions(selected_symptoms, k=top_k, min_prob=min_prob)

            if not top_preds:
                st.error("The model is not confident enough. Try adding more symptoms.")
            else:
                max_prob = top_preds[0][1]

                st.subheader("🧬 Possible Conditions")

                for i, (dis, prob) in enumerate(top_preds, start=1):
                    st.markdown(f"**{i}. {dis}** — _estimated probability ≈ `{prob:.2f}`_")

                if max_prob < confidence_cutoff:
                    st.error(
                        "The model's confidence is relatively low. "
                        "Please treat this only as a rough suggestion and consult a doctor."
                    )

                # Let user pick which disease to see in detail
                st.markdown("---")
                disease_names = [d for d, _ in top_preds]
                selected_dis_for_details = st.selectbox(
                    "View detailed information for:",
                    options=disease_names,
                )

                desc, med, die, lifestyle_changes = helper(selected_dis_for_details)

                st.subheader(f"📌 Detailed Information: {selected_dis_for_details}")

                if desc:
                    st.markdown("**Description**")
                    st.write(desc)

                col1, col2 = st.columns(2)

                with col1:
                    if lifestyle_changes:
                        st.markdown("**Lifestyle Changes**")
                        for i, l in enumerate(lifestyle_changes, start=1):
                            st.write(f"{i}. {l}")
                    else:
                        st.write("No specific lifestyle information available yet.")

                with col2:
                    if med:
                        st.markdown("**Medications**")
                        for i, m in enumerate(med, start=1):
                            st.write(f"{i}. {m}")
                    else:
                        st.write("No specific medication information available yet.")

                st.markdown("---")
                if die:
                    st.markdown("**Diet Suggestions**")
                    for i, d in enumerate(die, start=1):
                        st.write(f"{i}. {d}")
                else:
                    st.write("No specific diet information available yet.")


# ============================================================
# MAIN APP WITH SIDEBAR NAVIGATION
# ============================================================

def main():
    st.sidebar.title("🧬 Medical Assistant Suite")
    page = st.sidebar.radio(
        "Choose a tool:",
        ["Lab Report Analyzer", "Symptom-based Recommender"]
    )

    if page == "Lab Report Analyzer":
        lab_report_analyzer_page()
    else:
        symptom_recommender_page()


if __name__ == "__main__":
    main()

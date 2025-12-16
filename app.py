import streamlit as st
import numpy as np
import pandas as pd
import pickle

# ============================================================
# LOAD MODEL + METADATA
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


model, le, symptom_list = load_model_and_encoder()
description, medications, diets, lifestyle = load_metadata()

# Build mapping symptom -> index
symptoms_dict = {symptom: idx for idx, symptom in enumerate(symptom_list)}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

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
# STREAMLIT UI
# ============================================================

st.set_page_config(
    page_title="Medical Recommender System",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Medical Recommender System")
st.write(
    "Select your symptoms to view possible conditions and get "
    "**description, lifestyle changes, medications, and diet guidance**."
)
st.warning(
    "⚠️ This tool is for **educational purposes only** and is **not** a substitute for professional medical advice."
)

# Sidebar
st.sidebar.header("Settings")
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

            

import streamlit as st
import joblib
import json
import pandas as pd
from pathlib import Path
# List of common emotional words to act as a filter
EMOTION_WORDS = {
   EMOTION_WORDS = {
    # Positive
    "happy", "joy", "joyful", "love", "loved", "glad", "great", "wonderful", 
    "excited", "smile", "laugh", "proud", "amazing", "good", "nice", "fantastic",
    "delighted", "thrilled", "awesome", "beautiful", "enjoy", "enjoying",
    
    # Negative (Sadness/Anger/Fear)
    "sad", "sadness", "depressed", "cry", "tears", "upset", "terrible", 
    "awful", "horrible", "angry", "anger", "mad", "furious", "hate", "hated",
    "annoyed", "frustrated", "fear", "scared", "afraid", "terrified", "anxious",
    "worried", "nervous", "panic", "disgusting", "pain", "hurt",
    
    # NEW WORDS ADDED HERE:
    "lonely", "alone", "broken", "empty", "lost", "grief", "miserable", 
    "hopeless", "heartbroken", "devastated", "exhausted", "tired", "stress",
    "stressed", "overwhelmed", "guilty", "shame", "regret", "jealous",
    
    # Surprise/Shock
    "surprise", "surprised", "shocked", "shocking", "unbelievable", "incredible",
    "wow", "whoa", "omg", "can't", "cannot", "what", "no", "way", "happening"
}

st.set_page_config(page_title="Emotion Classifier", layout="wide")
st.title("Text Emotion Classification")

# Load Artifacts
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"

@st.cache_resource
def load_models():
    baseline = joblib.load(ARTIFACTS_DIR / "baseline_bow_lr.joblib")
    improved = joblib.load(ARTIFACTS_DIR / "improved_balanced_lr.joblib")
    return baseline, improved

@st.cache_data
def load_data():
    with open(ARTIFACTS_DIR / "label_names.json", "r") as f:
        label_names = json.load(f)
    with open(ARTIFACTS_DIR / "metrics.json", "r") as f:
        metrics = json.load(f)
    preds = pd.read_csv(ARTIFACTS_DIR / "test_predictions.csv")
    return label_names, metrics, preds

baseline_model, improved_model = load_models()
label_names, metrics, test_preds = load_data()

# Sidebar
# Sidebar settings
st.sidebar.header("Settings")
compare_mode = st.sidebar.checkbox("Compare Baseline vs Improved", value=True)

# Put the radio button OUTSIDE the if/else block so it's always visible when unchecked
if not compare_mode:
    model_choice = st.sidebar.radio("Choose Model", ["Baseline", "Improved"])

# --- Section 1: Text Input and Prediction ---
st.header("1. Try it yourself")
user_text = st.text_area("Enter English text here:", height=100)

if st.button("Predict Emotion"):
    # Handle empty input
    if not user_text or not user_text.strip():
        st.warning("⚠️ Please enter some text before predicting.")
    elif len(user_text.strip()) < 3:
        st.error("⚠️ Input is too short. Please enter a valid sentence.")
    elif not any(word in user_text.lower().split() for word in EMOTION_WORDS):
        st.error("⚠️ No clear emotion detected. Please enter a sentence that expresses a feeling (e.g., 'I am happy').")
        
    else:
        if compare_mode:
            # Predict with both models
            base_pred = baseline_model.predict([user_text])[0]
            imp_pred = improved_model.predict([user_text])[0]
            
            col1, col2 = st.columns(2)
            with col1:
                st.info(f"**Baseline (BoW + LR):** {label_names[str(base_pred)].capitalize()}")
            with col2:
                st.success(f"**Improved (Class Weights):** {label_names[str(imp_pred)].capitalize()}")
        else:
            # Predict with only the selected model
            m = baseline_model if model_choice == "Baseline" else improved_model
            pred = m.predict([user_text])[0]
            st.success(f"**Prediction:** {label_names[str(pred)].capitalize()}")

# Section 2: Visualizations
st.header("2. Visualizations")
tab1, tab2, tab3 = st.tabs(["F1 Scores", "Baseline CM", "Improved CM"])

with tab1:
    f1_df = pd.DataFrame({
        "Emotion": metrics["emotions"] * 2,
        "F1 Score": metrics["baseline_f1"] + metrics["improved_f1"],
        "Model": ["Baseline"] * 6 + ["Improved"] * 6
    })
    st.bar_chart(f1_df, x="Emotion", y="F1 Score", color="Model")

with tab2:
    st.image(str(ARTIFACTS_DIR / "baseline_cm.png"), use_column_width=True)

with tab3:
    st.image(str(ARTIFACTS_DIR / "improved_cm.png"), use_column_width=True)

# Section 3: Examples
st.header("3. Explore Examples")
only_errors = st.checkbox("Show only incorrect predictions")
if only_errors:
    display_df = test_preds[test_preds["improved_correct"] == False]
else:
    display_df = test_preds

st.dataframe(display_df[["text", "true_label", "baseline_pred", "improved_pred"]], use_container_width=True)

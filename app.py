import json
import io
import pandas as pd
import streamlit as st
import torch
import shap
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

st.set_page_config(page_title="SymptomTriage — LoRA Classifier", layout="wide")

st.title("SymptomTriage — Condition Classifier")
st.write("Enter a symptom description to predict the likely condition category. "
         "Powered by a DistilBERT model fine-tuned with LoRA (PEFT).")

with open("label_names.json") as f:
    LABEL_NAMES = json.load(f)

SPECIALTY_MAP = {
    "Psoriasis": "Dermatologist",
    "Varicose Veins": "Vascular Surgeon",
    "Typhoid": "General Physician",
    "Chicken pox": "General Physician / Pediatrician",
    "Impetigo": "Dermatologist",
    "Dengue": "General Physician / Infectious Disease Specialist",
    "Fungal infection": "Dermatologist",
    "Common Cold": "General Physician",
    "Pneumonia": "Pulmonologist",
    "Dimorphic Hemorrhoids": "Proctologist / General Surgeon",
    "Arthritis": "Rheumatologist / Orthopedist",
    "Acne": "Dermatologist",
    "Bronchial Asthma": "Pulmonologist",
    "Hypertension": "Cardiologist",
    "Migraine": "Neurologist",
    "Cervical spondylosis": "Orthopedist / Neurologist",
    "Jaundice": "Hepatologist / Gastroenterologist",
    "Malaria": "General Physician / Infectious Disease Specialist",
    "urinary tract infection": "Urologist",
    "allergy": "Allergist / Immunologist",
    "gastroesophageal reflux disease": "Gastroenterologist",
    "drug reaction": "Allergist / Dermatologist",
    "peptic ulcer disease": "Gastroenterologist",
    "diabetes": "Endocrinologist",
}

MODEL_STATS = {
    "Validation Accuracy": "97.08%",
    "Validation F1 (macro)": "97.04%",
    "Trainable Parameters": "756,504 / 67,728,432 (1.12%)",
    "Base Model": "distilbert-base-uncased",
    "Fine-tuning Method": "LoRA (r=8, alpha=16, target: q_lin, v_lin)",
    "Epochs": "8 (best checkpoint: epoch 7, auto-selected via F1-macro)",
    "Dataset": "Symptom2Disease (Kaggle), 24 classes, ~1200 rows",
}

SAMPLE_EXAMPLES = [
    "I have been experiencing a skin rash on my arms with a silver-like dusting.",
    "I have a persistent cough, chest tightness, and shortness of breath.",
    "I've had a throbbing headache on one side with sensitivity to light.",
    "I feel a burning sensation while urinating and frequent urge to urinate.",
    "My joints are swollen and painful, especially in the morning.",
    "I have a high fever, chills, and severe body aches for the past two days.",
]


@st.cache_resource
def load_model():
    base = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=len(LABEL_NAMES)
    )
    model = PeftModel.from_pretrained(base, "./symptom_lora_adapter")
    tokenizer = AutoTokenizer.from_pretrained("./symptom_lora_adapter")
    model.eval()
    return model, tokenizer


model, tokenizer = load_model()


def predict_proba(texts):
    """Takes a list of raw strings, returns softmax probabilities. Used by both
    the classify tab and SHAP (SHAP needs a function: list[str] -> probabilities)."""
    inputs = tokenizer(list(texts), return_tensors="pt", truncation=True,
                       padding=True, max_length=64)
    with torch.no_grad():
        logits = model(**inputs).logits
    return torch.softmax(logits, dim=-1).numpy()


def classify_text(text):
    probs = predict_proba([text])[0]
    top_idx = probs.argsort()[::-1][:3]
    return [(LABEL_NAMES[i], float(probs[i])) for i in top_idx]


if "input_text" not in st.session_state:
    st.session_state.input_text = SAMPLE_EXAMPLES[0]
if "history" not in st.session_state:
    st.session_state.history = []


tab_classify, tab_batch, tab_insights, tab_history = st.tabs(
    ["🔍 Classify", "📄 Batch Predict", "📊 Model Insights", "🕘 History"]
)

# ---------------- TAB 1: CLASSIFY ----------------
with tab_classify:
    st.subheader("Try a sample, or enter your own text")
    cols = st.columns(3)
    for i, example in enumerate(SAMPLE_EXAMPLES):
        with cols[i % 3]:
            label = example if len(example) < 40 else example[:37] + "..."
            if st.button(label, key=f"sample_{i}"):
                st.session_state.input_text = example

    text = st.text_area("Symptom description", key="input_text", height=100)

    if st.button("Classify", type="primary"):
        cleaned = text.strip()
        if len(cleaned) < 8:
            st.warning("Please enter a fuller symptom description (at least a few words) "
                       "for a reliable prediction.")
        else:
            top3 = classify_text(cleaned)
            top_label, top_conf = top3[0]

            st.success(f"Predicted category: **{top_label}**  ({top_conf*100:.1f}% confidence)")

            specialty = SPECIALTY_MAP.get(top_label, "General Physician")
            st.info(f"Suggested specialist: **{specialty}**")

            st.write("**Top 3 predictions:**")
            for label, conf in top3:
                st.write(f"- {label}: {conf*100:.1f}%")
                st.progress(conf)

            if top_conf < 0.5:
                st.warning("⚠️ Model confidence is low for this input — description may be "
                           "ambiguous or unlike anything in the training data.")

            with st.spinner("Computing SHAP explanation..."):
                try:
                    masker = shap.maskers.Text(tokenizer)
                    explainer = shap.Explainer(predict_proba, masker, output_names=LABEL_NAMES)
                    shap_values = explainer([cleaned])
                    st.write("**Which words drove this prediction:**")
                    import streamlit.components.v1 as components
                    html_plot = shap.plots.text(shap_values[0, :, top_label], display=False)
                    components.html(html_plot, height=150, scrolling=True)
                except Exception as e:
                    st.caption(f"(SHAP explanation unavailable: {e})")

            st.session_state.history.append({
                "text": cleaned,
                "prediction": top_label,
                "confidence": f"{top_conf*100:.1f}%",
                "specialty": specialty,
            })

# ---------------- TAB 2: BATCH PREDICT ----------------
with tab_batch:
    st.subheader("Upload a CSV for batch predictions")
    st.caption("CSV must have a column named 'text' with one symptom description per row.")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded is not None:
        df = pd.read_csv(uploaded)
        if "text" not in df.columns:
            st.error("CSV must contain a column named 'text'.")
        else:
            with st.spinner(f"Classifying {len(df)} rows..."):
                probs = predict_proba(df["text"].astype(str).tolist())
                preds = probs.argmax(axis=1)
                confs = probs.max(axis=1)
                df["predicted_category"] = [LABEL_NAMES[p] for p in preds]
                df["confidence"] = [f"{c*100:.1f}%" for c in confs]
                df["suggested_specialist"] = [
                    SPECIALTY_MAP.get(LABEL_NAMES[p], "General Physician") for p in preds
                ]
            st.success(f"Done — {len(df)} rows classified.")
            st.dataframe(df)

            csv_buffer = io.StringIO()
            df.to_csv(csv_buffer, index=False)
            st.download_button(
                "Download results as CSV",
                data=csv_buffer.getvalue(),
                file_name="symptom_predictions.csv",
                mime="text/csv",
            )

# ---------------- TAB 3: MODEL INSIGHTS ----------------
with tab_insights:
    st.subheader("About this model")
    with st.expander("Model details & real training metrics", expanded=True):
        for k, v in MODEL_STATS.items():
            st.write(f"**{k}:** {v}")

    st.subheader("Confusion matrix")
    try:
        st.image("confusion_matrix.png",
                 caption="Validation set confusion matrix (24 classes)")
    except Exception:
        st.caption("confusion_matrix.png not found in project folder.")

    st.caption(
        "Note: even at 97%+ accuracy, a small number of visually/symptomatically "
        "similar conditions (e.g. viral vs. bacterial infections with overlapping "
        "symptoms) show minor confusion — visible as faint off-diagonal cells above."
    )

# ---------------- TAB 4: HISTORY ----------------
with tab_history:
    st.subheader("Session prediction history")
    if not st.session_state.history:
        st.caption("No predictions yet this session — classify something in the first tab.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df)
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()
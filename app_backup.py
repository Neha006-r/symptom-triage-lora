import json
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

st.title("SymptomTriage — Condition Classifier")
st.write("Enter a symptom description to predict the likely condition category.")

with open("label_names.json") as f:
    LABEL_NAMES = json.load(f)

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

text = st.text_area(
    "Symptom description",
    "I have been experiencing a skin rash on my arms with a silver-like dusting."
)

if st.button("Classify"):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=64)
    with torch.no_grad():
        logits = model(**inputs).logits
    pred = torch.argmax(logits, dim=-1).item()
    st.success(f"Predicted category: **{LABEL_NAMES[pred]}**")
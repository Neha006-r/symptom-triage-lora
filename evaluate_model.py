import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

# Reload label names saved during training
with open("label_names.json") as f:
    label_names = json.load(f)
num_labels = len(label_names)

# Rebuild the same train/val split (same random_state = same split as training)
df = pd.read_csv("Symptom2Disease.csv")[["label", "text"]]
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
le.classes_ = np.array(label_names)  # restore the exact same label order used in training
df["label_id"] = le.transform(df["label"])

_, val_df = train_test_split(
    df, test_size=0.2, stratify=df["label_id"], random_state=42
)
val_ds = Dataset.from_pandas(val_df[["text", "label_id"]].reset_index(drop=True))

# Load tokenizer + base model + your trained LoRA adapter
tokenizer = AutoTokenizer.from_pretrained("./symptom_lora_adapter")
base_model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=num_labels
)
model = PeftModel.from_pretrained(base_model, "./symptom_lora_adapter")
model.eval()

# Run predictions over the validation set
def tokenize(text):
    return tokenizer(text, return_tensors="pt", truncation=True, padding="max_length", max_length=64)

y_true, y_pred = [], []
with torch.no_grad():
    for row in val_ds:
        inputs = tokenize(row["text"])
        logits = model(**inputs).logits
        pred = torch.argmax(logits, dim=-1).item()
        y_pred.append(pred)
        y_true.append(row["label_id"])

# Plot and save confusion matrix
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=label_names)
fig, ax = plt.subplots(figsize=(10, 10))
disp.plot(ax=ax, xticks_rotation=90)
plt.title("Symptom Triage Classification — Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("Saved confusion_matrix.png")
# %%
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from datasets import Dataset
import torch

# Detect the best available device automatically
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# %%
df = pd.read_csv("Symptom2Disease.csv")
df = df[["label", "text"]]
print(df["label"].nunique(), "classes")
print(df.head())

# %%
le = LabelEncoder()
df["label_id"] = le.fit_transform(df["label"])
num_labels = df["label_id"].nunique()

train_df, val_df = train_test_split(
    df, test_size=0.2, stratify=df["label_id"], random_state=42
)
print(f"Train: {len(train_df)}, Val: {len(val_df)}, Classes: {num_labels}")

# %%
train_ds = Dataset.from_pandas(train_df[["text", "label_id"]].reset_index(drop=True))
val_ds = Dataset.from_pandas(val_df[["text", "label_id"]].reset_index(drop=True))

# %%
from transformers import AutoTokenizer

model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=64)

train_ds = train_ds.map(tokenize, batched=True)
val_ds = val_ds.map(tokenize, batched=True)

train_ds = train_ds.rename_column("label_id", "labels")
val_ds = val_ds.rename_column("label_id", "labels")
train_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
val_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# %%
from transformers import AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model, TaskType

base_model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=num_labels
)

lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["q_lin", "v_lin"],
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()
# Note this output — it's your "under 1% of parameters" proof point for the resume/interviews

# %%
from transformers import TrainingArguments, Trainer
import numpy as np
import evaluate

accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
        "f1_macro": f1.compute(predictions=preds, references=labels, average="macro")["f1"],
    }

args = TrainingArguments(
    output_dir="./symptom_lora_checkpoints",
    learning_rate=1e-3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=8,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    use_cpu=(device == "cpu"),
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
)

trainer.train()
# This is the slow step on CPU — grab a coffee, watch the epoch/loss numbers print

# %%
# Save the label names alongside the model so the app can map predictions back to specialty names
import json
with open("label_names.json", "w") as f:
    json.dump(list(le.classes_), f)

model.save_pretrained("./symptom_lora_adapter")
tokenizer.save_pretrained("./symptom_lora_adapter")
print("Saved adapter to ./symptom_lora_adapter")
import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from transformers import (
    BertTokenizer,
    BertForSequenceClassification
)

from preprocess import load_data


# Load trained model
model = BertForSequenceClassification.from_pretrained(
    "models/emotion_model"
)

tokenizer = BertTokenizer.from_pretrained(
    "models/emotion_model"
)

model.eval()

# Load test dataset
test_df = load_data(
    "dataset/test.tsv"
)

# Convert GoEmotions multi-labels to single label
test_df["label"] = test_df["label"].astype(str)

test_df["label"] = test_df["label"].apply(
    lambda x: int(x.split(",")[0])
)

predictions = []
actuals = []

print("Generating predictions...")

for _, row in test_df.iterrows():

    text = str(row["text"])

    actual = int(row["label"])

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = model(**inputs)

    pred = torch.argmax(
        outputs.logits,
        dim=1
    ).item()

    predictions.append(pred)
    actuals.append(actual)

print("\nClassification Report:\n")

print(
    classification_report(
        actuals,
        predictions,
        zero_division=0
    )
)

# Confusion Matrix
cm = confusion_matrix(
    actuals,
    predictions
)

plt.figure(figsize=(14, 12))

sns.heatmap(
    cm,
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

os.makedirs("outputs", exist_ok=True)
plt.savefig(
    "outputs/confusion_matrix.png"
)

print(
    "\nConfusion matrix saved to outputs/confusion_matrix.png"
)

plt.show()
import pandas as pd
import torch

from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)

from datasets import Dataset

from sklearn.model_selection import train_test_split

from preprocess import load_data

# GoEmotions has 27 emotions + neutral (label ids 0-27)
NUM_LABELS = 28

# Load datasets.
# dataset/test.tsv is NOT used here: it is held out for src/evaluate.py, so the
# reported scores measure performance on text the model has never seen.
train_df = load_data("dataset/train.tsv")
dev_df = load_data("dataset/dev.tsv")


def to_single_label(frame):
    # Convert multi-label emotions like "0,1,11" into a single label (the first one)
    frame = frame.copy()
    frame["label"] = frame["label"].astype(str).apply(
        lambda x: int(x.split(",")[0])
    )
    return frame


train_df = to_single_label(train_df)
dev_df = to_single_label(dev_df)

print(train_df.head())

print(train_df["label"].value_counts())

# Subsample for faster CPU training (stratified, so every emotion keeps its share)
train_df, _ = train_test_split(
    train_df,
    train_size=10000,
    random_state=42,
    stratify=train_df["label"]
)

test_df = dev_df.sample(
    n=min(3000, len(dev_df)),
    random_state=42
)
tokenizer = BertTokenizer.from_pretrained(
    "bert-base-uncased"
)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

train_dataset = Dataset.from_pandas(train_df, preserve_index=False)
test_dataset = Dataset.from_pandas(test_df, preserve_index=False)

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

train_dataset.set_format(
    "torch",
    columns=[
        "input_ids",
        "attention_mask",
        "label"
    ]
)

test_dataset.set_format(
    "torch",
    columns=[
        "input_ids",
        "attention_mask",
        "label"
    ]
)

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=NUM_LABELS
)

training_args = TrainingArguments(
    output_dir="models",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    logging_steps=50
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

trainer.train()

model.save_pretrained("models/emotion_model")
tokenizer.save_pretrained("models/emotion_model")
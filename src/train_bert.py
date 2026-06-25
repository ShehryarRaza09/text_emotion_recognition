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

# Load datasets
train_df = load_data("dataset/train.tsv")
dev_df = load_data("dataset/dev.tsv")
test_df = load_data("dataset/test.tsv")

df = pd.concat(
    [train_df, dev_df, test_df],
    ignore_index=True
)

# Convert multi-label emotions like:
# "0,1,11"
# "3,4,22"
# into single label:
# 0
# 3

df["label"] = df["label"].astype(str)

df["label"] = df["label"].apply(
    lambda x: int(x.split(",")[0])
)

print(df.head())

print(df["label"].value_counts())

train_df, test_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["label"]
)
train_df = train_df.sample(
    n=10000,
    random_state=42
)

test_df = test_df.sample(
    n=3000,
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

train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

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

num_labels = len(df["label"].unique())

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=num_labels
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
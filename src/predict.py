import torch

from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Pretrained RoBERTa fine-tuned on GoEmotions (27 emotions + neutral).
# It is a *multi-label* model: each emotion gets an independent sigmoid score.
MODEL_NAME = "SamLowe/roberta-base-go_emotions"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

# Label names come from the model itself so they always match its outputs
emotion_labels = {
    int(i): name.capitalize() for i, name in model.config.id2label.items()
}


def predict_emotions(text, top_k=3):
    """Return the top_k (emotion, score) pairs, highest first.

    Scores are independent probabilities (0-1) because the model is multi-label.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("Please enter some text.")

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.sigmoid(outputs.logits)[0]
    scores, indices = torch.topk(probs, k=min(top_k, probs.numel()))

    return [
        (emotion_labels.get(int(i), "Unknown"), float(s))
        for s, i in zip(scores, indices)
    ]


def predict_emotion(text):
    """Return (most likely emotion, its probability)."""
    return predict_emotions(text, top_k=1)[0]

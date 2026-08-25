import torch

from transformers import RobertaForSequenceClassification, RobertaTokenizer

model = RobertaForSequenceClassification.from_pretrained("SamLowe/roberta-base-go_emotions", num_labels=28)
tokenizer = RobertaTokenizer.from_pretrained("SamLowe/roberta-base-go_emotions")
emotion_labels = {
    0: "Admiration",
    1: "Amusement",
    2: "Anger",
    3: "Annoyance",
    4: "Approval",
    5: "Caring",
    6: "Confusion",
    7: "Curiosity",
    8: "Desire",
    9: "Disappointment",
    10: "Disapproval",
    11: "Disgust",
    12: "Embarrassment",
    13: "Excitement",
    14: "Fear",
    15: "Gratitude",
    16: "Grief",
    17: "Joy",
    18: "Love",
    19: "Nervousness",
    20: "Optimism",
    21: "Pride",
    22: "Realization",
    23: "Relief",
    24: "Remorse",
    25: "Sadness",
    26: "Surprise",
    27: "Neutral"
}
model = RobertaForSequenceClassification.from_pretrained("SamLowe/roberta-base-go_emotions", num_labels=28)
tokenizer = RobertaTokenizer.from_pretrained("SamLowe/roberta-base-go_emotions")
model.eval()

def predict_emotion(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(
        outputs.logits,
        dim=1
    )

    confidence = torch.max(probs).item()

    prediction = int(torch.argmax(
        probs,
        dim=1
    ).item())

    predicted_emotion = emotion_labels.get(
        prediction,
        "Unknown"
    )

    predicted_emotion = emotion_labels.get(
    prediction,
    "Unknown"
    )

    return predicted_emotion, confidence

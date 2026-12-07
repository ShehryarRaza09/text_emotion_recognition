# Text Emotion Recognition

A Natural Language Processing project that predicts the emotion expressed in a piece of text,
using Transformer models trained on Google's **GoEmotions** dataset (27 emotions + neutral).

## Features

- Emotion classification into 28 classes (admiration, amusement, anger, … , surprise, neutral)
- Streamlit web app showing the top 3 emotions with confidence scores
- Scripts to fine-tune and evaluate your own BERT model

## How it works

- **Web app (`app.py`)** uses the pretrained
  [`SamLowe/roberta-base-go_emotions`](https://huggingface.co/SamLowe/roberta-base-go_emotions) model.
  It is *multi-label*: each emotion gets an independent probability (sigmoid), so a sentence can be, for example,
  both "Joy" and "Gratitude".
- **Training (`src/train_bert.py`)** fine-tunes `bert-base-uncased` on `dataset/train.tsv` (first label of each
  example, 10k-sample stratified subset, 1 epoch – sized for CPU) and validates on `dataset/dev.tsv`.
  The model is saved to `models/emotion_model/`.
- **Evaluation (`src/evaluate.py`)** scores that BERT model on the held-out `dataset/test.tsv`
  (never seen during training) and saves a confusion matrix to `outputs/confusion_matrix.png`.

## Dataset

`dataset/*.tsv` are the GoEmotions splits: `text <TAB> label ids (comma-separated) <TAB> comment id`.

| Split | Rows |
|---|---|
| train | 43,410 |
| dev | 5,426 |
| test | 5,427 |

## Setup

```bash
git clone https://github.com/ShehryarRaza09/text_emotion_recognition.git
cd text_emotion_recognition

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app.py
```

The first run downloads the RoBERTa model (~500 MB).

## Train and evaluate your own model

Run from the project root:

```bash
python src/train_bert.py
python src/evaluate.py
```

## Technologies

- Python, PyTorch, Hugging Face Transformers & Datasets
- Streamlit
- scikit-learn, pandas, matplotlib, seaborn

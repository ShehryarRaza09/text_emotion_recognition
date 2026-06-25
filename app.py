import streamlit as st

from src.predict import predict_emotion

st.title(
    "Text Emotion Recognition"
)

user_text = st.text_area(
    "Enter Text"
)

if st.button(
    "Predict Emotion"
):

    emotion, confidence = predict_emotion(
        user_text
    )

    st.success(
        f"Predicted Emotion: {emotion}"
    )

    st.info(
        f"Confidence: {confidence*100:.2f}%"
    )
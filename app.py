import streamlit as st

st.title(
    "Text Emotion Recognition"
)


@st.cache_resource(show_spinner="Loading emotion model...")
def load_predictor():
    from src.predict import predict_emotions
    return predict_emotions


predict_emotions = load_predictor()

user_text = st.text_area(
    "Enter Text"
)

if st.button(
    "Predict Emotion"
):

    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        results = predict_emotions(user_text, top_k=3)
        emotion, confidence = results[0]

        st.success(
            f"Predicted Emotion: {emotion}"
        )

        st.info(
            f"Confidence: {confidence*100:.2f}%"
        )

        st.caption("Top emotions (each scored independently, so they don't add up to 100%):")
        for name, score in results:
            st.progress(min(max(score, 0.0), 1.0), text=f"{name}: {score*100:.1f}%")

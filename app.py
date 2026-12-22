import pickle
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore", category=UserWarning)

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
VECTORIZER_PATH = MODEL_DIR / "cv.pkl"
MODEL_PATH = MODEL_DIR / "model.pkl"

st.set_page_config(
    page_title="Review Sentiment Analyzer",
    page_icon="💬",
    layout="wide",
)

st.markdown("""
<style>
    .main {background: #f7f9fc;}
    .block-container {padding-top: 2rem; max-width: 1100px;}
    .hero {
        padding: 1.5rem 1.8rem; border-radius: 18px;
        background: linear-gradient(120deg, #172554, #2563eb);
        color: white; margin-bottom: 1.2rem;
    }
    .hero h1 {color: white; margin: 0 0 .35rem 0;}
    .hero p {color: #dbeafe; margin: 0;}
    .result {
        padding: 1.2rem; border-radius: 14px; text-align: center;
        border: 1px solid #dbe3ef; background: white;
    }
    .result h2 {margin: .25rem 0; font-size: 2rem;}
    .muted {color: #64748b;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    # Only load pickle files that you trust. Pickle files can execute code
    # during loading; do not replace these with files from unknown sources.
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return vectorizer, model


st.markdown("""
<div class="hero">
  <h1>💬 Review Sentiment Analyzer</h1>
  <p>Analyze customer reviews using your trained CountVectorizer and
  Multinomial Naive Bayes model.</p>
</div>
""", unsafe_allow_html=True)

try:
    vectorizer, model = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the model files: {exc}")
    st.info("Check that models/cv.pkl and models/model.pkl are present.")
    st.stop()

if not hasattr(model, "predict") or not hasattr(vectorizer, "transform"):
    st.error("The uploaded files do not contain a compatible model and vectorizer.")
    st.stop()

model_classes = list(model.classes_)
if len(model_classes) != 2:
    st.warning(f"This app was designed for binary sentiment. Model classes: {model_classes}")

st.sidebar.header("Prediction settings")
st.sidebar.caption("Map the model's numeric classes to sentiment labels.")
default_negative = model_classes[0]
default_positive = model_classes[-1]
negative_class = st.sidebar.selectbox(
    "Class representing Negative",
    options=model_classes,
    index=model_classes.index(default_negative),
)
positive_options = [c for c in model_classes if c != negative_class]
positive_class = st.sidebar.selectbox(
    "Class representing Positive",
    options=positive_options,
    index=0,
)
label_map = {negative_class: "Negative", positive_class: "Positive"}

def sentiment_label(prediction):
    return label_map.get(prediction, f"Class {prediction}")

def predict_review(review):
    transformed = vectorizer.transform([review])
    prediction = model.predict(transformed)[0]
    confidence = None
    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(transformed)[0]
        class_probabilities = dict(zip(model.classes_, probabilities))
        confidence = float(class_probabilities.get(prediction, max(probabilities)))
    return prediction, confidence, probabilities

tab_single, tab_batch, tab_about = st.tabs(
    ["✍️ Single review", "📁 Batch CSV prediction", "ℹ️ About"]
)

with tab_single:
    st.subheader("Analyze one review")
    review = st.text_area(
        "Enter a customer review",
        placeholder="Example: The product quality is excellent and delivery was very fast!",
        height=150,
    )
    if st.button("Analyze sentiment", type="primary", use_container_width=True):
        if not review.strip():
            st.warning("Please enter a review before predicting.")
        else:
            try:
                prediction, confidence, probabilities = predict_review(review.strip())
                label = sentiment_label(prediction)
                color = "#dcfce7" if label == "Positive" else "#fee2e2"
                st.markdown(
                    f'<div class="result" style="background:{color}">'
                    f'<div class="muted">Predicted sentiment</div>'
                    f'<h2>{label}</h2>'
                    f'<div>Model class: {prediction}</div></div>',
                    unsafe_allow_html=True,
                )
                if confidence is not None:
                    st.metric("Prediction confidence", f"{confidence:.1%}")
                if probabilities is not None:
                    prob_df = pd.DataFrame({
                        "Class": [sentiment_label(c) for c in model.classes_],
                        "Probability": [float(p) for p in probabilities],
                    })
                    st.bar_chart(prob_df.set_index("Class"))
            except Exception as exc:
                st.exception(exc)

with tab_batch:
    st.subheader("Analyze reviews from a CSV file")
    st.write("Upload a CSV containing a column with review text.")
    uploaded = st.file_uploader("Choose CSV file", type=["csv"])
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            st.write("Preview", data.head())
            text_column = st.selectbox(
                "Select the review/text column",
                options=list(data.columns),
            )
            if st.button("Predict all reviews", type="primary"):
                texts = data[text_column].fillna("").astype(str)
                valid_mask = texts.str.strip().ne("")
                transformed = vectorizer.transform(texts.tolist())
                predictions = model.predict(transformed)
                data["predicted_class"] = predictions
                data["sentiment"] = [sentiment_label(p) for p in predictions]
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(transformed)
                    data["confidence"] = [
                        float(row[list(model.classes_).index(pred)])
                        for row, pred in zip(probabilities, predictions)
                    ]
                data.loc[~valid_mask, "sentiment"] = "Empty review"
                data.loc[~valid_mask, "predicted_class"] = ""
                st.success(f"Completed predictions for {int(valid_mask.sum())} non-empty reviews.")
                st.dataframe(data, use_container_width=True)
                csv_bytes = data.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download predictions CSV",
                    data=csv_bytes,
                    file_name="review_sentiment_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except Exception as exc:
            st.error(f"Unable to process this CSV: {exc}")

with tab_about:
    st.subheader("Model details")
    st.markdown("""
    - **Text vectorizer:** CountVectorizer (`cv.pkl`)
    - **Classifier:** Multinomial Naive Bayes (`model.pkl`)
    - **Output:** Positive or Negative sentiment
    - **Input:** A single review or a CSV file containing review text

    The class-to-sentiment mapping is configurable in the sidebar. Confirm
    that class `0` means Negative and class `1` means Positive for your
    training dataset before using the predictions in production.
    """)
    st.caption(
        f"Loaded model classes: {model_classes} · "
        f"Vectorizer vocabulary size: {len(getattr(vectorizer, 'vocabulary_', {})):,}"
    )

st.divider()
st.caption("Review Sentiment Analyzer · Streamlit")

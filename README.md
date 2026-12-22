# Review Sentiment Analyzer (Streamlit)

A Streamlit frontend that uses the supplied CountVectorizer and Multinomial Naive Bayes pickle files to classify reviews as Positive or Negative.

## Project structure

```text
review_sentiment_streamlit/
├── app.py
├── requirements.txt
├── README.md
└── models/
    ├── cv.pkl
    └── model.pkl
```

## Run locally

Recommended: Python 3.10–3.12.

```bash
# 1. Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the app
streamlit run app.py
```

The app will open in your browser, usually at `http://localhost:8501`.

## Features

- Single-review sentiment prediction
- Confidence/probability display (when supported by the model)
- Batch prediction from CSV
- Download predicted results as a CSV
- Sidebar mapping for the model's class labels

## Important: verify class mapping

The app initially maps the first model class to Negative and the other class to Positive. Check this against the labels used while training your model. You can change the mapping in the sidebar.

## Compatibility note

The supplied pickle artifacts were serialized with scikit-learn 1.7.2. The requirements pin that version to reduce pickle compatibility issues.

## Security note

Pickle files can execute code when loaded. Use only pickle files from a trusted source. These files are included because they were supplied for this project.
# Review-sentiment-analysis

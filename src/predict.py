import math
import os
from typing import Any, Dict

import joblib

from src.preprocessing import clean_user_input

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")

MIN_WORD_COUNT = 3

_model = None
_vectorizer = None


def load_artifacts():
    global _model, _vectorizer

    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained model not found at '{MODEL_PATH}'. "
                "Run 'python3 -m src.train' first."
            )
        _model = joblib.load(MODEL_PATH)

    if _vectorizer is None:
        if not os.path.exists(VECTORIZER_PATH):
            raise FileNotFoundError(
                f"TF-IDF vectorizer not found at '{VECTORIZER_PATH}'. "
                "Run 'python3 -m src.train' first."
            )
        _vectorizer = joblib.load(VECTORIZER_PATH)

    return _model, _vectorizer


def _sigmoid(x: float) -> float:
    try:
        return 1 / (1 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


def _get_confidence(model, features, prediction: str) -> Dict[str, Any]:
    """
    Returns a dict with 'confidence' (0-1) and 'confidence_type', which
    describes whether the score is a calibrated probability or an
    approximation derived from the model's decision function.
    """
    classes = list(model.classes_)

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        class_index = classes.index(prediction)
        return {
            "confidence": float(proba[class_index]),
            "confidence_type": "calibrated_probability",
        }

    if hasattr(model, "decision_function"):
        # LinearSVC (and similar margin-based models) do not produce
        # calibrated probabilities. The distance from the decision
        # boundary is passed through a sigmoid to give an interpretable
        # 0-1 "confidence" score, but this is an approximation of
        # prediction certainty based on margin distance, NOT a true
        # probability estimate.
        score = model.decision_function(features)[0]
        prob_positive_class = _sigmoid(score)  # confidence of classes_[1]
        if prediction == classes[1]:
            confidence = prob_positive_class
        else:
            confidence = 1 - prob_positive_class
        return {
            "confidence": float(confidence),
            "confidence_type": "approximate_margin_based",
        }

    return {"confidence": None, "confidence_type": "unavailable"}


def explain_prediction(cleaned_text: str, top_n: int = 8) -> Dict[str, Any]:
    """
    Returns the words/phrases in the input that most influenced the
    prediction, based on (TF-IDF weight x model coefficient) for each
    term present in the text. Only supported for linear models that
    expose a `coef_` attribute (e.g. Linear SVM, Logistic Regression).

    Returns a dict with:
        - available: whether an explanation could be produced
        - fake_terms: list of (term, contribution) pushing toward FAKE
        - real_terms: list of (term, contribution) pushing toward REAL
    """
    model, vectorizer = load_artifacts()

    if not hasattr(model, "coef_"):
        return {"available": False, "fake_terms": [], "real_terms": []}

    classes = list(model.classes_)
    feature_names = vectorizer.get_feature_names_out()
    coef = model.coef_[0]

    features = vectorizer.transform([cleaned_text])
    nonzero_indices = features.nonzero()[1]

    contributions = []
    for idx in nonzero_indices:
        tfidf_value = features[0, idx]
        contributions.append((feature_names[idx], float(tfidf_value * coef[idx])))

    # Positive contribution pushes toward classes[1]; negative toward classes[0].
    toward_class1 = sorted(
        (c for c in contributions if c[1] > 0), key=lambda c: c[1], reverse=True
    )[:top_n]
    toward_class0 = sorted(
        (c for c in contributions if c[1] < 0), key=lambda c: c[1]
    )[:top_n]

    fake_terms = toward_class1 if classes[1] == "FAKE" else toward_class0
    real_terms = toward_class1 if classes[1] == "REAL" else toward_class0

    return {
        "available": True,
        "fake_terms": fake_terms,
        "real_terms": real_terms,
    }


def predict_news(text: Any) -> Dict[str, Any]:
    """
    Predicts whether a piece of news text is REAL or FAKE using the
    saved TF-IDF vectorizer and best trained model.

    Returns a dictionary with:
        - prediction: 'REAL', 'FAKE', or None if input was invalid
        - confidence: float between 0 and 1, or None if unavailable
        - confidence_type: how the confidence score was derived
        - cleaned_text: the text after preprocessing
        - word_count: word count of the cleaned text
        - status: 'ok' or a description of why prediction was skipped
    """
    if not isinstance(text, str):
        return {
            "prediction": None,
            "confidence": None,
            "confidence_type": None,
            "cleaned_text": "",
            "word_count": 0,
            "status": "invalid_input_type",
        }

    cleaned_text = clean_user_input(text)
    word_count = len(cleaned_text.split())

    if word_count < MIN_WORD_COUNT:
        return {
            "prediction": None,
            "confidence": None,
            "confidence_type": None,
            "cleaned_text": cleaned_text,
            "word_count": word_count,
            "status": "input_too_short",
        }

    model, vectorizer = load_artifacts()

    features = vectorizer.transform([cleaned_text])
    prediction = model.predict(features)[0]
    confidence_info = _get_confidence(model, features, prediction)
    explanation = explain_prediction(cleaned_text)

    return {
        "prediction": str(prediction),
        "confidence": confidence_info["confidence"],
        "confidence_type": confidence_info["confidence_type"],
        "cleaned_text": cleaned_text,
        "word_count": word_count,
        "status": "ok",
        "explanation": explanation,
    }


def _run_sample_tests():
    print("=== Prediction Pipeline Test ===\n")

    sample_article = (
        "WASHINGTON (Reuters) - The Federal Reserve on Wednesday raised "
        "interest rates by a quarter percentage point and signaled it "
        "expects to continue gradually tightening monetary policy, saying "
        "the U.S. economy remains on solid footing despite trade tensions. "
        "The central bank's policy-setting committee voted unanimously to "
        "lift the benchmark overnight lending rate to a range of 2.00 "
        "percent to 2.25 percent, the third rate increase this year."
    )

    print("Test 1: Normal article-length input")
    result_1 = predict_news(sample_article)
    for key, value in result_1.items():
        print(f"  {key}: {value}")

    print("\nTest 2: Empty input")
    result_2 = predict_news("")
    for key, value in result_2.items():
        print(f"  {key}: {value}")

    print("\nTest 3: Invalid input type (non-string)")
    result_3 = predict_news(12345)
    for key, value in result_3.items():
        print(f"  {key}: {value}")

    print("\nTest 4: Extremely short input")
    result_4 = predict_news("Breaking news")
    for key, value in result_4.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    _run_sample_tests()

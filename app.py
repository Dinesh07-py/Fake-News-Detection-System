import json
import os
from datetime import datetime

import streamlit as st

from src.predict import predict_news, MODEL_PATH, VECTORIZER_PATH

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

MIN_WORD_COUNT = 3
METADATA_PATH = os.path.join("models", "best_model_metadata.json")

SAMPLE_ARTICLES = {
    "Sample: Reuters-style report": (
        "WASHINGTON (Reuters) - The Federal Reserve on Wednesday raised "
        "interest rates by a quarter percentage point and signaled it "
        "expects to continue gradually tightening monetary policy, saying "
        "the U.S. economy remains on solid footing despite trade tensions. "
        "The central bank's policy-setting committee voted unanimously to "
        "lift the benchmark overnight lending rate to a range of 2.00 "
        "percent to 2.25 percent, the third rate increase this year."
    ),
    "Sample: Sensational claim": (
        "You won't believe what scientists don't want you to know! A secret "
        "government memo reveals that officials have been hiding the truth "
        "from the public for decades. Share this before it gets taken down "
        "by the mainstream media who refuse to report on it."
    ),
}


# ----------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------

def inject_css():
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 12% -10%, rgba(41, 98, 255, 0.18) 0%, rgba(0,0,0,0) 45%),
                radial-gradient(circle at 100% 0%, rgba(0, 200, 255, 0.10) 0%, rgba(0,0,0,0) 40%),
                linear-gradient(180deg, #05070d 0%, #060a14 40%, #04060c 100%);
        }

        html, body, [class*="css"] {
            color: #dbe4f5;
        }

        #MainMenu, footer {visibility: hidden;}

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1080px;
        }

        h1, h2, h3, h4, p, span, label, li {
            color: #dbe4f5;
        }

        /* Hero header */
        .hero {
            background: linear-gradient(120deg, #050912 0%, #0b1633 45%, #123577 100%);
            border-radius: 20px;
            padding: 2.1rem 2.4rem;
            color: #eaf0ff;
            margin-bottom: 1.6rem;
            border: 1px solid rgba(76, 141, 255, 0.25);
            box-shadow: 0 0 0 1px rgba(76,141,255,0.05), 0 18px 40px -18px rgba(20, 90, 255, 0.45);
        }
        .hero h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 750;
            letter-spacing: -0.01em;
            color: #f2f6ff;
        }
        .hero p {
            margin: 0.45rem 0 0 0;
            font-size: 1rem;
            color: #9db3e0;
        }
        .hero-badges {
            margin-top: 1rem;
            display: flex;
            gap: 0.5rem;
            flex-wrap: wrap;
        }
        .hero-badge {
            background: rgba(76, 141, 255, 0.12);
            border: 1px solid rgba(76, 141, 255, 0.35);
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.78rem;
            color: #bcd0f7;
        }

        /* Generic card */
        .card {
            background: linear-gradient(180deg, #0a0e18 0%, #080b13 100%);
            border-radius: 16px;
            padding: 1.4rem 1.5rem;
            border: 1px solid rgba(76, 141, 255, 0.16);
            box-shadow: 0 14px 30px -20px rgba(0, 0, 0, 0.8);
        }

        .section-label {
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.72rem;
            font-weight: 700;
            color: #5b7bb8;
            margin-bottom: 0.4rem;
        }

        /* Result banners */
        .result-banner {
            border-radius: 16px;
            padding: 1.3rem 1.6rem;
            display: flex;
            align-items: center;
            gap: 1rem;
            margin-bottom: 1rem;
        }
        .result-banner.real {
            background: linear-gradient(120deg, rgba(37, 200, 130, 0.14), rgba(37, 200, 130, 0.05));
            border: 1px solid rgba(52, 211, 153, 0.4);
        }
        .result-banner.fake {
            background: linear-gradient(120deg, rgba(255, 70, 70, 0.14), rgba(255, 70, 70, 0.05));
            border: 1px solid rgba(255, 99, 99, 0.4);
        }
        .result-icon {
            font-size: 2.1rem;
            line-height: 1;
        }
        .result-title {
            font-size: 1.35rem;
            font-weight: 750;
            margin: 0;
        }
        .result-banner.real .result-title { color: #4ade80; }
        .result-banner.fake .result-title { color: #f87171; }
        .result-sub {
            margin: 0.15rem 0 0 0;
            font-size: 0.9rem;
            color: #93a3c4;
        }

        /* Confidence bar */
        .conf-wrap {
            margin-top: 0.3rem;
        }
        .conf-track {
            width: 100%;
            height: 10px;
            border-radius: 999px;
            background: rgba(255,255,255,0.06);
            overflow: hidden;
        }
        .conf-fill {
            height: 100%;
            border-radius: 999px;
        }
        .conf-fill.real { background: linear-gradient(90deg, #22c98a, #12a06a); box-shadow: 0 0 12px rgba(34,201,138,0.5); }
        .conf-fill.fake { background: linear-gradient(90deg, #ff5d5d, #d43f3f); box-shadow: 0 0 12px rgba(255,93,93,0.5); }
        .conf-caption {
            font-size: 0.78rem;
            color: #6b7ba0;
            margin-top: 0.35rem;
        }

        /* Stat tiles */
        .stat-tile {
            background: rgba(76, 141, 255, 0.06);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            border: 1px solid rgba(76, 141, 255, 0.16);
            text-align: center;
        }
        .stat-tile .stat-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #eaf0ff;
        }
        .stat-tile .stat-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #6b7ba0;
            margin-top: 0.15rem;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: #020306;
            border-right: 1px solid rgba(76, 141, 255, 0.14);
        }
        section[data-testid="stSidebar"] * {
            color: #b9c8ea !important;
        }
        section[data-testid="stSidebar"] h3 {
            color: #eaf0ff !important;
        }
        section[data-testid="stSidebar"] .stAlert {
            background: rgba(255, 190, 60, 0.08);
            border: 1px solid rgba(255, 190, 60, 0.3);
        }
        section[data-testid="stSidebar"] hr {
            border-color: rgba(76, 141, 255, 0.14);
        }
        .sidebar-metric-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            padding: 0.3rem 0;
            border-bottom: 1px solid rgba(76, 141, 255, 0.1);
        }
        .sidebar-metric-row span:last-child {
            font-weight: 700;
            color: #5ea0ff !important;
        }
        .pipeline-step {
            background: rgba(76, 141, 255, 0.08);
            border: 1px solid rgba(76, 141, 255, 0.14);
            border-radius: 8px;
            padding: 0.45rem 0.7rem;
            margin-bottom: 0.35rem;
            font-size: 0.82rem;
            color: #aebfe6 !important;
        }

        /* Buttons */
        div.stButton > button {
            border-radius: 10px;
            font-weight: 600;
            background: rgba(76, 141, 255, 0.08);
            color: #cddaf5;
            border: 1px solid rgba(76, 141, 255, 0.3);
        }
        div.stButton > button:hover {
            border-color: rgba(94, 160, 255, 0.7);
            color: #ffffff;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(120deg, #1857d1, #123577);
            border: 1px solid rgba(94, 160, 255, 0.6);
            color: #ffffff;
            box-shadow: 0 8px 20px -8px rgba(24, 87, 209, 0.7);
        }

        textarea, .stTextArea textarea {
            border-radius: 12px !important;
            background-color: #070a12 !important;
            color: #dbe4f5 !important;
            border: 1px solid rgba(76, 141, 255, 0.2) !important;
        }

        /* Explanation chips */
        .explain-note {
            font-size: 0.82rem;
            color: #6b7ba0;
            margin: 0.2rem 0 0.7rem 0;
        }
        .chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-bottom: 0.9rem;
        }
        .chip {
            border-radius: 999px;
            padding: 0.28rem 0.75rem;
            font-size: 0.82rem;
            font-weight: 600;
            border: 1px solid transparent;
        }
        .chip.fake {
            background: rgba(255, 93, 93, 0.12);
            border-color: rgba(255, 99, 99, 0.35);
            color: #ff8a8a;
        }
        .chip.real {
            background: rgba(34, 201, 138, 0.12);
            border-color: rgba(52, 211, 153, 0.35);
            color: #4ade80;
        }

        /* Dataframe / expander */
        [data-testid="stExpander"] {
            background: rgba(76, 141, 255, 0.04);
            border: 1px solid rgba(76, 141, 255, 0.14);
            border-radius: 10px;
        }
        .stDataFrame {
            border: 1px solid rgba(76, 141, 255, 0.14);
            border-radius: 10px;
            overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def artifacts_available() -> bool:
    return os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)


def load_metadata() -> dict:
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def get_model_name(metadata: dict) -> str:
    return metadata.get("model_name", "Unknown")


def init_session_state():
    if "history" not in st.session_state:
        st.session_state.history = []
    if "article_text" not in st.session_state:
        st.session_state.article_text = ""
    if "last_result" not in st.session_state:
        st.session_state.last_result = None


def clear_input():
    st.session_state.article_text = ""
    st.session_state.last_result = None


def load_sample(sample_text: str):
    st.session_state.article_text = sample_text
    st.session_state.last_result = None


# ----------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------

def render_hero():
    st.markdown(
        """
        <div class="hero">
            <h1>📰 Fake News Detector</h1>
            <p>Paste any news article and get an instant machine-learning read on whether it looks REAL or FAKE.</p>
            <div class="hero-badges">
                <span class="hero-badge">TF-IDF features</span>
                <span class="hero-badge">Classical ML model</span>
                <span class="hero-badge">Runs locally on your text</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(metadata: dict):
    with st.sidebar:
        st.markdown("### 📰 About")
        st.write(
            "A classical machine-learning text classifier. It uses TF-IDF "
            "features and a trained model to label news text as **REAL** "
            "or **FAKE** based on patterns learned from a labeled "
            "training dataset."
        )

        st.markdown("---")
        st.markdown("### 🔀 Pipeline")
        for step in ["News Article", "Text Preprocessing", "TF-IDF Vectorizer", "ML Model", "REAL / FAKE"]:
            st.markdown(f'<div class="pipeline-step">{step}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 🧠 Model")
        metrics = metadata.get("evaluation_metrics", {})
        rows = [
            ("Model", get_model_name(metadata)),
            ("Accuracy", f"{metrics.get('accuracy', 0) * 100:.1f}%" if metrics.get("accuracy") is not None else "—"),
            ("Precision", f"{metrics.get('precision', 0) * 100:.1f}%" if metrics.get("precision") is not None else "—"),
            ("Recall", f"{metrics.get('recall', 0) * 100:.1f}%" if metrics.get("recall") is not None else "—"),
            ("F1 score", f"{metrics.get('f1_score', 0) * 100:.1f}%" if metrics.get("f1_score") is not None else "—"),
        ]
        for label, value in rows:
            st.markdown(
                f'<div class="sidebar-metric-row"><span>{label}</span><span>{value}</span></div>',
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("### ⚠️ Disclaimer")
        st.warning(
            "This tool classifies text based on patterns learned from its "
            "training data. It does not independently verify facts and is "
            "not a definitive fact-checking system. Use the 'Why this "
            "prediction' section on each result to see exactly which words "
            "drove the model's decision."
        )


def render_result(result: dict, model_name: str):
    prediction = result["prediction"]
    confidence = result["confidence"]
    confidence_type = result["confidence_type"]
    css_class = "real" if prediction == "REAL" else "fake"
    icon = "✅" if prediction == "REAL" else "🚫"
    label_text = "Looks REAL" if prediction == "REAL" else "Looks FAKE"

    st.markdown('<div class="section-label">Result</div>', unsafe_allow_html=True)

    banner_html = f"""
    <div class="result-banner {css_class}">
        <div class="result-icon">{icon}</div>
        <div>
            <p class="result-title">{label_text}</p>
            <p class="result-sub">Prediction from the {model_name} model, based on learned text patterns.</p>
        </div>
    </div>
    """
    st.markdown(banner_html, unsafe_allow_html=True)

    if confidence is not None:
        confidence_pct = confidence * 100
        note = (
            "Approximate confidence, derived from distance to the model's decision boundary "
            "(not a calibrated probability)."
            if confidence_type == "approximate_margin_based"
            else "Calibrated model confidence."
        )
        st.markdown(
            f"""
            <div class="conf-wrap">
                <div style="display:flex; justify-content:space-between; font-size:0.85rem; color:#3f4658;">
                    <span>Confidence</span><span style="font-weight:700;">{confidence_pct:.1f}%</span>
                </div>
                <div class="conf-track">
                    <div class="conf-fill {css_class}" style="width:{confidence_pct:.1f}%;"></div>
                </div>
                <div class="conf-caption">{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    c1, c2, c3 = st.columns(3)
    for col, value, label in (
        (c1, result["word_count"], "Word Count"),
        (c2, len(result["cleaned_text"]), "Character Count"),
        (c3, model_name, "Model Used"),
    ):
        with col:
            st.markdown(
                f"""
                <div class="stat-tile">
                    <div class="stat-value">{value}</div>
                    <div class="stat-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    render_explanation(result.get("explanation"))


def render_explanation(explanation):
    if not explanation or not explanation.get("available"):
        return

    fake_terms = explanation.get("fake_terms") or []
    real_terms = explanation.get("real_terms") or []

    if not fake_terms and not real_terms:
        return

    st.write("")
    st.markdown('<div class="section-label">Why this prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="explain-note">These are the words and phrases in your text that most '
        "influenced the model's decision, based on the weight it learned for each term during "
        "training. This shows what the model keyed on — not whether the content is actually "
        "true.</div>",
        unsafe_allow_html=True,
    )

    if fake_terms:
        st.markdown('<div style="font-size:0.82rem; color:#93a3c4; margin-bottom:0.3rem;">Pushed toward FAKE</div>', unsafe_allow_html=True)
        chips = "".join(f'<span class="chip fake">{term}</span>' for term, _ in fake_terms)
        st.markdown(f'<div class="chip-row">{chips}</div>', unsafe_allow_html=True)

    if real_terms:
        st.markdown('<div style="font-size:0.82rem; color:#93a3c4; margin-bottom:0.3rem;">Pushed toward REAL</div>', unsafe_allow_html=True)
        chips = "".join(f'<span class="chip real">{term}</span>' for term, _ in real_terms)
        st.markdown(f'<div class="chip-row">{chips}</div>', unsafe_allow_html=True)


def render_history():
    st.markdown('<div class="section-label">Session History</div>', unsafe_allow_html=True)

    if not st.session_state.history:
        st.caption("No predictions made yet in this session.")
        return

    real_count = sum(1 for e in st.session_state.history if e["prediction"] == "REAL")
    fake_count = sum(1 for e in st.session_state.history if e["prediction"] == "FAKE")

    m1, m2, m3 = st.columns(3)
    for col, value, label in (
        (m1, len(st.session_state.history), "Total Checked"),
        (m2, real_count, "Predicted REAL"),
        (m3, fake_count, "Predicted FAKE"),
    ):
        with col:
            st.markdown(
                f"""
                <div class="stat-tile">
                    <div class="stat-value">{value}</div>
                    <div class="stat-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    with st.expander(f"View all {len(st.session_state.history)} predictions", expanded=False):
        table_rows = [
            {
                "Timestamp": entry["timestamp"],
                "Prediction": entry["prediction"],
                "Confidence": (
                    f"{entry['confidence'] * 100:.1f}%"
                    if entry["confidence"] is not None
                    else "N/A"
                ),
                "Word Count": entry["word_count"],
            }
            for entry in reversed(st.session_state.history)
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)


def main():
    inject_css()
    init_session_state()
    metadata = load_metadata()
    model_name = get_model_name(metadata)

    render_sidebar(metadata)
    render_hero()

    if not artifacts_available():
        st.error(
            "The trained model or TF-IDF vectorizer could not be found. "
            "Please run `python3 -m src.train` first to generate "
            "`models/best_model.pkl` and `models/tfidf_vectorizer.pkl`."
        )
        return

    st.markdown('<div class="section-label">Try a sample</div>', unsafe_allow_html=True)
    sample_cols = st.columns(len(SAMPLE_ARTICLES))
    for col, (label, text) in zip(sample_cols, SAMPLE_ARTICLES.items()):
        with col:
            st.button(
                label,
                use_container_width=True,
                on_click=load_sample,
                args=(text,),
            )

    st.markdown('<div class="section-label">Article text</div>', unsafe_allow_html=True)
    st.text_area(
        "Paste your news article here",
        height=220,
        key="article_text",
        label_visibility="collapsed",
        placeholder="Paste a news headline and/or body text here...",
    )

    col_analyze, col_clear = st.columns([3, 1])
    with col_analyze:
        analyze_clicked = st.button("🔍 Analyze News", type="primary", use_container_width=True)
    with col_clear:
        st.button("Clear", on_click=clear_input, use_container_width=True)

    if analyze_clicked:
        article_text = st.session_state.article_text

        try:
            result = predict_news(article_text)
        except FileNotFoundError:
            st.error(
                "The trained model or vectorizer file is missing. "
                "Please contact the project administrator or run the "
                "training pipeline again."
            )
            result = None
        except Exception:
            st.error(
                "Something went wrong while analyzing this article. "
                "Please try again with different text."
            )
            result = None

        if result is not None:
            if result["status"] == "invalid_input_type":
                st.warning("Please enter valid text to analyze.")
            elif result["status"] == "input_too_short":
                st.warning(
                    f"Please enter a longer article. A minimum of "
                    f"{MIN_WORD_COUNT} meaningful words is required "
                    f"after text cleaning."
                )
            elif result["status"] == "ok":
                st.session_state.last_result = result
                st.session_state.history.append(
                    {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "prediction": result["prediction"],
                        "confidence": result["confidence"],
                        "word_count": result["word_count"],
                    }
                )

    if st.session_state.last_result is not None:
        st.write("")
        st.markdown('<div class="card">', unsafe_allow_html=True)
        render_result(st.session_state.last_result, model_name)
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    render_history()
    st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()

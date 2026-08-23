# Fake News Detection System

A machine-learning-based NLP application that predicts whether a news article or headline is **REAL** or **FAKE** using TF-IDF feature extraction and classical supervised learning. The trained model is served through an interactive **Streamlit** web application.

> **Important:** This project is a style-and-pattern classifier, not a fact-checking system. It does not verify claims against the internet or external knowledge sources. Its predictions are based on statistical patterns learned from the training dataset.

## ✨ Features

- REAL / FAKE news classification
- TF-IDF feature extraction using unigrams and bigrams
- Comparison of four classical machine-learning models
- Linear SVM selected as the production model
- Approximate confidence score for predictions
- "Why this prediction" explanation showing influential words/phrases
- Input validation for very short or invalid text
- One-click sample articles for quick testing
- Prediction history during the current Streamlit session
- Running REAL / FAKE / total prediction counts
- Model metrics displayed directly from saved metadata
- Confusion matrices and model-comparison charts
- Custom dark black-and-blue Streamlit interface

## 🧠 How It Works

The system follows an end-to-end NLP pipeline:

```text
True.csv + Fake.csv
        ↓
Data Cleaning & Preprocessing
        ↓
Combine Title + Body
        ↓
Remove URLs / HTML / Dateline / Noise
        ↓
Remove Duplicates
        ↓
TF-IDF Vectorization
        ↓
Train & Compare ML Models
        ↓
Select Best Model (Linear SVM)
        ↓
Save Model + Vectorizer + Metadata
        ↓
Streamlit Prediction Interface
        ↓
REAL / FAKE + Confidence + Explanation
```

## 📊 Dataset

The project uses two CSV files:

- `True.csv` — real news articles
- `Fake.csv` — fake news articles

Each article contains:

- Title
- Body text
- Subject
- Date

The dataset contains approximately **44,900 articles**:

| Label | Articles |
|---|---:|
| FAKE | 23,490 |
| REAL | 21,418 |

The data primarily covers U.S. political news from approximately 2016–2018.

## 🔧 Preprocessing

The preprocessing pipeline:

1. Combines the real and fake datasets.
2. Assigns `REAL` / `FAKE` labels.
3. Removes rows missing both title and body.
4. Combines title and body into one text field.
5. Removes the `(Reuters) -` dateline prefix.
6. Removes URLs, HTML tags, and HTML entities.
7. Converts text to lowercase.
8. Removes non-alphabetic characters.
9. Collapses extra whitespace.
10. Removes rows that become empty.
11. Removes exact duplicate articles.
12. Saves the cleaned dataset to:

```text
data/processed/processed_news.csv
```

Removing the Reuters dateline is important because otherwise the model could learn a shortcut such as associating the word `Reuters` directly with the REAL class.

## 🔢 TF-IDF Feature Extraction

The project uses `TfidfVectorizer` with:

```text
max_features = 5000
ngram_range = (1, 2)
min_df = 5
max_df = 0.7
stop_words = "english"
```

This produces a sparse **5,000-dimensional representation** of each article using individual words and two-word phrases.

## 🤖 Model Comparison

Four classical machine-learning models are trained on the same TF-IDF features.

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| **Linear SVM** | **98.62%** | **98.90%** | **98.10%** | **98.50%** |
| Logistic Regression | 98.04% | 98.56% | 97.18% | 97.86% |
| Random Forest | 97.67% | 98.91% | 96.01% | 97.43% |
| Multinomial Naive Bayes | 93.66% | 93.08% | 93.18% | 93.13% |

The dataset is split **80/20** into training and test sets using stratification and random seed `42`.

Because Linear SVM achieved the best overall performance, it is saved as the production model.

## 🔍 Explainable Predictions

For linear models, the application calculates the contribution of words and phrases using:

```text
TF-IDF weight × learned model coefficient
```

The UI surfaces the strongest contributors that pushed the prediction toward:

- **FAKE**
- **REAL**

These explanations show what the model used statistically; they are **not causal evidence** that a particular word proves an article is fake or real.

## 📈 Confidence Score

For models with `predict_proba`, the application can use a probability output.

Linear SVM does not natively provide calibrated probabilities. Therefore, its decision-boundary distance is passed through a sigmoid transformation to produce an interpretable **0–100% approximate, margin-based confidence score**.

This score should **not** be interpreted as a calibrated probability of correctness.

## 🖥️ Web Application

The Streamlit application provides:

### Main Panel

- Project hero/header
- Sample REAL article
- Sample FAKE article
- Article/headline text area
- Analyze button
- Clear button
- Prediction result card
- Confidence bar
- Word and character statistics
- Model information
- "Why this prediction" explanation
- Session prediction history

### Sidebar

- Project overview
- Visual processing pipeline
- Live model metrics
- Accuracy, precision, recall, and F1
- Persistent limitations disclaimer

## 🗂️ Project Structure

A recommended project structure is:

```text
Fake News Detection System/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   │   ├── True.csv
│   │   └── Fake.csv
│   │
│   └── processed/
│       └── processed_news.csv
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── models/
│   ├── model.joblib
│   └── vectorizer.joblib
│
├── results/
│   ├── preprocessing_report.json
│   ├── model_metadata.json
│   ├── confusion_matrix_*.png
│   └── model_comparison*.png
│
└── tests/
    └── test_preprocessing.py
```

> File names may differ slightly depending on the final implementation. The important separation is between raw data, processed data, source code, saved models, results, and tests.

## ⚙️ Installation

### 1. Clone or open the project

Open the project folder in VS Code.

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If `requirements.txt` is not available, install the core packages:

```bash
pip install pandas numpy scikit-learn nltk matplotlib seaborn joblib streamlit
```

## ▶️ Running the Project

### Preprocess the dataset

Run the preprocessing script:

```bash
python src/preprocessing.py
```

This generates:

```text
data/processed/processed_news.csv
```

### Train the models

```bash
python src/train.py
```

The training process:

- Loads processed data
- Creates TF-IDF features
- Trains four models
- Evaluates each model
- Selects Linear SVM
- Saves the production model and vectorizer
- Generates evaluation results and charts

### Launch the Streamlit application

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

## 🧪 Testing

Run the preprocessing tests with:

```bash
pytest
```

The tests are intended to verify important preprocessing behavior and help prevent accidental changes to the data-cleaning pipeline.

## ⚠️ Limitations

### 1. It does not determine objective truth

The model learns linguistic patterns associated with the labels in its dataset. A well-written fake article can be classified as REAL, while a genuine article with unusual wording can be classified as FAKE.

### 2. Dataset bias

The dataset is heavily associated with Reuters as the REAL source and a limited set of misinformation sources as FAKE. The model may therefore learn source-specific writing patterns.

### 3. Historical and narrow dataset

The data is largely U.S. political news from 2016–2018. Performance on modern news, other countries, sports, science, local news, or other domains is not established.

### 4. Reported accuracy can be optimistic

The reported 98%+ accuracy is measured on a held-out portion of the same dataset and time period. It should not be interpreted as 98% real-world fact-checking accuracy.

### 5. No external fact verification

The system does not check:

- Sources
- Dates
- Quotes
- Statistics
- Named entities
- Publishing domains
- External fact-checking databases

### 6. Confidence is approximate for Linear SVM

The displayed confidence is a transformed decision-margin score, not a calibrated probability.

### 7. Explanations are correlational

The explanation panel shows statistically influential terms. It does not prove that those terms are inherently associated with misinformation.

### 8. Whole-article classification

The system assigns one prediction to the submitted text. It does not separately evaluate individual claims or sentences.

### 9. Static model

The trained model does not automatically learn from new articles, corrections, or user feedback.

### 10. English-only

The training data and TF-IDF configuration are designed for English text.

## 🚀 Future Improvements

Potential upgrades include:

- Claim extraction and claim-level verification
- Search/API-based evidence retrieval
- Integration with fact-checking services
- Source and domain reliability analysis
- More recent and diverse training data
- Multilingual support
- Transformer models such as BERT/RoBERTa
- Probability calibration
- SHAP/LIME explanations
- Sentence-level classification
- User feedback and retraining
- Automated model monitoring
- Prediction-drift detection
- Separate model-serving API
- Scheduled retraining pipeline
- Automated testing and production deployment

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| pandas | Data processing |
| NumPy | Numerical operations |
| scikit-learn | TF-IDF and machine learning |
| NLTK | NLP utilities during exploration |
| Matplotlib | Visualization |
| Seaborn | Evaluation charts |
| Joblib | Model/vectorizer persistence |
| Streamlit | Interactive web application |

## 📌 Project Scope

This project demonstrates a complete classical NLP workflow:

```text
Data
→ Cleaning
→ Feature Engineering
→ Model Training
→ Model Comparison
→ Evaluation
→ Model Selection
→ Prediction
→ Explainability
→ Web Interface
```

Its primary purpose is to demonstrate how traditional NLP and machine-learning techniques can be combined into a usable end-to-end application.

## 📄 Disclaimer

This project should be treated as an **educational machine-learning demonstration**, not as a reliable replacement for professional journalism, human verification, or dedicated fact-checking services.

A prediction of `REAL` does not prove that an article is true, and a prediction of `FAKE` does not prove that an article is false.

---

## 👨‍💻 Project

**Fake News Detection System**

Built using classical NLP, TF-IDF feature engineering, supervised machine learning, and Streamlit.

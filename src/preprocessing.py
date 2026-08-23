import os
import re
from typing import Tuple

import pandas as pd


RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
PROCESSED_FILE = os.path.join(PROCESSED_DIR, "processed_news.csv")

REUTERS_DATELINE_PATTERN = re.compile(
    r"^\s*[A-Za-z0-9\.\,\'\s]{2,60}\(Reuters\)\s*-\s*"
)
URL_PATTERN = re.compile(r"http\S+|www\.\S+")
HTML_PATTERN = re.compile(r"<.*?>")
HTML_ENTITY_PATTERN = re.compile(r"&[a-zA-Z]+;|&#\d+;")
NON_ALPHA_PATTERN = re.compile(r"[^a-zA-Z\s]")
MULTI_SPACE_PATTERN = re.compile(r"\s+")


def load_raw_datasets(raw_dir: str = RAW_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    true_path = os.path.join(raw_dir, "True.csv")
    fake_path = os.path.join(raw_dir, "Fake.csv")

    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)

    return true_df, fake_df


def combine_and_label(true_df: pd.DataFrame, fake_df: pd.DataFrame) -> pd.DataFrame:
    true_df = true_df.copy()
    fake_df = fake_df.copy()

    true_df["label"] = "REAL"
    fake_df["label"] = "FAKE"

    combined = pd.concat([true_df, fake_df], ignore_index=True)
    return combined


def remove_reuters_dateline(text: str) -> str:
    return REUTERS_DATELINE_PATTERN.sub("", text)


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = remove_reuters_dateline(text)
    text = URL_PATTERN.sub(" ", text)
    text = HTML_PATTERN.sub(" ", text)
    text = HTML_ENTITY_PATTERN.sub(" ", text)
    text = text.lower()
    text = NON_ALPHA_PATTERN.sub(" ", text)
    text = MULTI_SPACE_PATTERN.sub(" ", text)
    text = text.strip()

    return text


def build_combined_text_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    title = df["title"].fillna("").astype(str)
    # The Reuters dateline (e.g. "WASHINGTON (Reuters) -") only ever appears
    # at the very start of the article body, never inside the title. It is
    # removed here, before the title is prepended, so the pattern still
    # matches the true start of the body text.
    body = df["text"].fillna("").astype(str).apply(remove_reuters_dateline)

    df["raw_combined_text"] = (title + " " + body).str.strip()
    df["text"] = df["raw_combined_text"].apply(clean_text)

    return df


def run_preprocessing_pipeline(
    raw_dir: str = RAW_DIR,
    output_path: str = PROCESSED_FILE,
) -> Tuple[pd.DataFrame, dict]:
    report = {}

    true_df, fake_df = load_raw_datasets(raw_dir)
    report["true_raw_count"] = len(true_df)
    report["fake_raw_count"] = len(fake_df)

    combined = combine_and_label(true_df, fake_df)
    report["combined_raw_count"] = len(combined)

    missing_before = combined[["title", "text"]].isnull().sum().to_dict()
    report["missing_values_before"] = missing_before

    combined = combined.dropna(subset=["title", "text"], how="all")
    report["rows_dropped_fully_missing_title_and_text"] = (
        report["combined_raw_count"] - len(combined)
    )

    combined = build_combined_text_column(combined)

    empty_after_cleaning = (combined["text"].str.len() == 0).sum()
    report["empty_after_cleaning"] = int(empty_after_cleaning)
    combined = combined[combined["text"].str.len() > 0]

    before_dedup = len(combined)
    combined = combined.drop_duplicates(subset=["text"], keep="first")
    report["duplicates_removed"] = before_dedup - len(combined)

    combined = combined.reset_index(drop=True)

    final_columns = ["title", "text", "subject", "date", "label"]
    combined = combined[final_columns]

    report["final_count"] = len(combined)
    report["final_class_distribution"] = (
        combined["label"].value_counts().to_dict()
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    combined.to_csv(output_path, index=False)

    return combined, report


def clean_user_input(raw_text: str) -> str:
    return clean_text(raw_text)


if __name__ == "__main__":
    _, run_report = run_preprocessing_pipeline()
    for key, value in run_report.items():
        print(f"{key}: {value}")

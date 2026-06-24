"""
训练 sklearn TF-IDF + LogisticRegression 分类器（轻量fallback）。

用法:
  "C:/Program Files/Python310/python.exe" tools/train_sklearn.py \
    --train combined_train.jsonl \
    --output src/fallback_model
"""
import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--output", type=str, default="src/fallback_model")
    args = parser.parse_args()

    # Load data
    texts, labels = [], []
    with open(args.train, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                item = json.loads(line)
                texts.append(item["question"])
                labels.append(item["label"])

    print(f"Loaded {len(texts)} samples")
    print(f"Label distribution: {dict(Counter(labels))}")

    # Train
    print("Training TF-IDF + LogisticRegression...")
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 3),
            analyzer="char_wb",
            min_df=2,
            max_df=0.95,
        )),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            multi_class="multinomial",
            solver="lbfgs",
            n_jobs=-1,
        )),
    ])

    pipeline.fit(texts, labels)
    accuracy = pipeline.score(texts, labels)
    print(f"Training accuracy: {accuracy:.4f}")

    # Save
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "sklearn_model.pkl", "wb") as f:
        pickle.dump(pipeline.named_steps["clf"], f)
    with open(output_dir / "vectorizer.pkl", "wb") as f:
        pickle.dump(pipeline.named_steps["tfidf"], f)

    print(f"Model saved to {output_dir}/")
    print(f"  - sklearn_model.pkl (classifier)")
    print(f"  - vectorizer.pkl (TF-IDF vectorizer)")


if __name__ == "__main__":
    main()

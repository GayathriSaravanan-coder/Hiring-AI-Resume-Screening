import argparse
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent


def clean(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9+# ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
   parser = argparse.ArgumentParser(description="Fit the resume TF-IDF vectorizer.")
   parser.add_argument(
       "--output",
       type=Path,
       default=ROOT / "models" / "tfidf.pkl",
       help="Output path (default: models/tfidf.pkl)",
   )
   args = parser.parse_args()

   df = pd.read_csv(ROOT / "data" / "Resume.csv")
   df = df.drop_duplicates(subset="Resume_str")
   df["clean"] = df["Resume_str"].apply(clean)

   tfidf = TfidfVectorizer(
       stop_words="english",
       ngram_range=(1, 2),
       min_df=3,
       max_df=0.8,
       sublinear_tf=True,
       max_features=50000,
   )
   tfidf.fit(df["clean"])

   model_path = args.output.resolve()
   model_dir = model_path.parent
   model_dir.mkdir(parents=True, exist_ok=True)
   joblib.dump(tfidf, model_path)
   print(f"Saved {model_path}. Vocabulary size: {len(tfidf.vocabulary_)}")


if __name__ == "__main__":
    main()
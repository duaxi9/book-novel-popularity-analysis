
import pandas as pd
from pathlib import Path

print("=" * 50)
print("DATA CLEANING - BOOK POPULARITY PROJECT")
print("=" * 50)


scraped_path = Path("data/raw/books_scraped.csv")
original_path = Path("data/raw/books.csv")
output_path = Path("data/processed/books_cleaned.csv")

scraped = pd.read_csv(scraped_path)
original = pd.read_csv(original_path)

print("\nScraped dataset:", scraped.shape)
print("Original dataset:", original.shape)


scraped = scraped[
    scraped["status"].astype(str).str.lower() == "ok"
].copy()

scraped = scraped.dropna(subset=["url"])
scraped = scraped.drop_duplicates(subset=["url"])


original = original.drop_duplicates(subset=["url"])


df = scraped[["url"]].merge(
    original,
    on="url",
    how="inner",
    validate="one_to_one"
)

print("\nMatched books:", len(df))


text_columns = [
    "title", "author", "publisher", "isbn",
    "genres", "description", "overall_label"
]

for column in text_columns:
    df[column] = df[column].astype("string").str.strip()


df["date_published"] = pd.to_datetime(
    df["date_published"],
    errors="coerce"
)


numeric_columns = [
    "overall_value",
    "review_count_stated",
    "review_count_parsed",
    "n_rave",
    "n_positive",
    "n_mixed",
    "n_pan",
    "mean_score"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )


df = df.dropna(subset=["title", "overall_label"])


output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)


print("\n" + "=" * 50)
print("CLEANING RESULTS")
print("=" * 50)

print("\nFinal dataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nPopularity distribution:")
print(df["overall_label"].value_counts())

print("\nFirst 5 books:")
print(df.head().to_string())

print("\nCleaned dataset saved successfully!")
print("Location:", output_path)

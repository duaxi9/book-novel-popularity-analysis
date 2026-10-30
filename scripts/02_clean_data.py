
import pandas as pd
import re
from pathlib import Path

print("=" * 50)
print("DATA CLEANING - BOOK POPULARITY PROJECT")
print("=" * 50)

# 1. Load original dataset
input_path = Path("data/raw/books_dataset.csv")
output_path = Path("data/processed/books_cleaned.csv")

df = pd.read_csv(input_path)

print("\nOriginal dataset shape:", df.shape)

# 2. Rename incorrect column name
df.rename(columns={"Tittle": "Title"}, inplace=True)

# 3. Remove exact duplicates
duplicates = df.duplicated().sum()
df.drop_duplicates(inplace=True)

print("\nDuplicates removed:", duplicates)

# 4. Clean publication year
df["Year of publication"] = (
    df["Year of publication"]
    .astype("string")
    .str.extract(r"(\d{4})")[0]
)

df["Year of publication"] = pd.to_numeric(
    df["Year of publication"], errors="coerce"
)

# 5. Extract number of pages
df["Number of pages"] = (
    df["Number of pages"]
    .astype("string")
    .str.extract(r"(\d+)")[0]
)

df["Number of pages"] = pd.to_numeric(
    df["Number of pages"], errors="coerce"
)

# 6. Extract price
df["Price"] = (
    df["Price"]
    .astype("string")
    .str.extract(r"\$([\d,]+\.?\d*)")[0]
)

df["Price"] = pd.to_numeric(
    df["Price"].str.replace(",", "", regex=False),
    errors="coerce"
)

# 7. Clean number of ratings
df["Num Ratings"] = (
    df["Num Ratings"]
    .astype("string")
    .str.replace(",", "", regex=False)
    .str.extract(r"(\d+)")[0]
)

df["Num Ratings"] = pd.to_numeric(
    df["Num Ratings"], errors="coerce"
)

# 8. Clean number of reviews
df["Num Reviews"] = (
    df["Num Reviews"]
    .astype("string")
    .str.replace(",", "", regex=False)
    .str.extract(r"(\d+)")[0]
)

df["Num Reviews"] = pd.to_numeric(
    df["Num Reviews"], errors="coerce"
)

# 9. Convert rating to numeric
df["Rating"] = pd.to_numeric(
    df["Rating"], errors="coerce"
)

# 10. Clean text columns
for column in ["Title", "Category", "Author"]:
    df[column] = df[column].astype("string").str.strip()

# 11. Remove rows without essential information
df.dropna(
    subset=[
        "Title",
        "Author",
        "Year of publication",
        "Rating",
        "Num Ratings"
    ],
    inplace=True
)

# 12. Save cleaned dataset
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

# 13. Display results
print("\nCleaned dataset shape:", df.shape)

print("\nNew column types:")
print(df.dtypes)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nFirst 5 cleaned books:")
print(df.head())

print("\nCleaned dataset saved successfully!")
print("File location:", output_path)

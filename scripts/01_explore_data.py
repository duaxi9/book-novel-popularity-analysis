
import pandas as pd
from pathlib import Path

print("=" * 55)
print("BOOK POPULARITY PROJECT - DATA EXPLORATION")
print("=" * 55)

file_path = Path("data/raw/books.csv")


if not file_path.exists():
    print("ERROR: Dataset not found!")
    print("Expected location:", file_path)
    raise SystemExit(1)


df = pd.read_csv(file_path)

print("\n1. DATASET INFORMATION")
print("-" * 55)

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])


print("\n2. COLUMN NAMES")
print("-" * 55)
print(df.columns.tolist())


print("\n3. FIRST FIVE BOOKS")
print("-" * 55)
print(df.head().to_string())


print("\n4. DATA TYPES AND NON-NULL VALUES")
print("-" * 55)
df.info()


print("\n5. MISSING VALUES")
print("-" * 55)
print(df.isnull().sum().to_string())


print("\n6. DUPLICATE RECORDS")
print("-" * 55)
print("Duplicate rows:", df.duplicated().sum())


print("\n7. NUMERICAL STATISTICS")
print("-" * 55)
print(df.describe().to_string())


if "overall_label" in df.columns:
    print("\n8. REVIEW CLASSIFICATION DISTRIBUTION")
    print("-" * 55)
    print(df["overall_label"].value_counts().to_string())

print("\n" + "=" * 55)
print("DATA EXPLORATION COMPLETED SUCCESSFULLY!")
print("=" * 55)

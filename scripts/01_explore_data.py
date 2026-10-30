
import pandas as pd
from pathlib import Path

# 1. Locate the dataset
file_path = Path("data/raw/books_dataset.csv")

# 2. Load the dataset
df = pd.read_csv(file_path)

# 3. Display basic information
print("=" * 50)
print("BOOK POPULARITY ANALYSIS PROJECT")
print("=" * 50)

print("\n1. Dataset dimensions:")
print(df.shape)

print("\n2. First 5 books:")
print(df.head())

print("\n3. Column names:")
print(df.columns.tolist())

print("\n4. Dataset information:")
df.info()

print("\n5. Missing values:")
print(df.isnull().sum())

print("\n6. Duplicate rows:")
print(df.duplicated().sum())

print("\n7. Statistical summary:")
print(df.describe(include="all"))

print("\nExploration completed!")

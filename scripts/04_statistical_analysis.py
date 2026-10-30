
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. LOAD CLEANED DATA
# ==========================================

file_path = Path("data/processed/books_cleaned.csv")
df = pd.read_csv(file_path)

print("=" * 60)
print("STATISTICAL ANALYSIS - BOOK POPULARITY")
print("=" * 60)

# Convert numerical columns
numeric_columns = [
    "Rating",
    "Num Ratings",
    "Num Reviews",
    "Number of pages",
    "Year of publication",
    "Price"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ==========================================
# 2. DESCRIPTIVE STATISTICS
# ==========================================

print("\n1. DESCRIPTIVE STATISTICS")

print(
    df[numeric_columns].describe().round(2)
)

# ==========================================
# 3. POPULARITY STATISTICS
# ==========================================

print("\n2. POPULARITY STATISTICS")

print("Average number of ratings:",
      round(df["Num Ratings"].mean(), 2))

print("Median number of ratings:",
      round(df["Num Ratings"].median(), 2))

print("Maximum number of ratings:",
      df["Num Ratings"].max())

print("Minimum number of ratings:",
      df["Num Ratings"].min())

# ==========================================
# 4. CORRELATION ANALYSIS
# ==========================================

print("\n3. CORRELATION WITH BOOK POPULARITY")

df["Log Num Ratings"] = np.log1p(df["Num Ratings"])

correlation_columns = [
    "Rating",
    "Num Reviews",
    "Number of pages",
    "Year of publication",
    "Price",
    "Log Num Ratings"
]

correlations = (
    df[correlation_columns]
    .corr(numeric_only=True)["Log Num Ratings"]
    .sort_values(ascending=False)
)

print(correlations.round(3))

# ==========================================
# 5. CATEGORY ANALYSIS
# ==========================================

print("\n4. POPULARITY BY CATEGORY")

category_analysis = (
    df.groupby("Category")
    .agg(
        Number_of_Books=("Title", "count"),
        Average_Rating=("Rating", "mean"),
        Average_Ratings_Count=("Num Ratings", "mean"),
        Median_Ratings_Count=("Num Ratings", "median")
    )
    .sort_values(
        by="Average_Ratings_Count",
        ascending=False
    )
)

print(category_analysis.round(2).to_string())

# Save category analysis
category_analysis.to_csv(
    "results/category_statistical_analysis.csv"
)

# ==========================================
# 6. POPULARITY DISTRIBUTION
# ==========================================

print("\n5. POPULARITY DISTRIBUTION")

low_threshold = df["Num Ratings"].quantile(0.25)
high_threshold = df["Num Ratings"].quantile(0.75)

df["Popularity"] = pd.cut(
    df["Num Ratings"],
    bins=[-np.inf, low_threshold, high_threshold, np.inf],
    labels=["Low", "Medium", "High"],
    include_lowest=True
)

print("Low popularity threshold:", round(low_threshold, 2))
print("High popularity threshold:", round(high_threshold, 2))

print("\nNumber of books in each class:")
print(df["Popularity"].value_counts())

# ==========================================
# 7. FINAL RESULTS
# ==========================================

print("\n" + "=" * 60)
print("STATISTICAL ANALYSIS COMPLETED!")
print("=" * 60)

print("\nTotal books analyzed:", len(df))
print("Average book rating:", round(df["Rating"].mean(), 2))
print("Average popularity:", round(df["Num Ratings"].mean(), 2))

print("\nResults saved in the results folder.")

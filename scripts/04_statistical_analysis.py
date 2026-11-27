
import pandas as pd
from pathlib import Path

print("=" * 55)
print("STATISTICAL ANALYSIS - BOOK POPULARITY PROJECT")
print("=" * 55)

# 1. Load cleaned dataset
df = pd.read_csv("data/processed/books_cleaned.csv")

# 2. Convert numeric columns
numeric_columns = [
    "review_count_parsed",
    "overall_value",
    "n_rave",
    "n_positive",
    "n_mixed",
    "n_pan",
    "mean_score"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# 3. General information
print("\n1. DATASET INFORMATION")
print("Number of books:", len(df))
print("Number of columns:", len(df.columns))

# 4. Descriptive statistics
print("\n2. DESCRIPTIVE STATISTICS")
print(df[numeric_columns].describe().round(2))

# 5. Popularity distribution
print("\n3. POPULARITY DISTRIBUTION")
print(df["overall_label"].value_counts())

print("\nPopularity percentages:")
print(
    (df["overall_label"].value_counts(normalize=True) * 100)
    .round(2)
)

# 6. Average review count by label
print("\n4. AVERAGE REVIEWS BY POPULARITY LABEL")
print(
    df.groupby("overall_label")["review_count_parsed"]
    .mean()
    .round(2)
)

# 7. Critics' review statistics
print("\n5. CRITICS' REVIEW STATISTICS")
print("Average reviews:", round(df["review_count_parsed"].mean(), 2))
print("Median reviews:", df["review_count_parsed"].median())
print("Maximum reviews:", df["review_count_parsed"].max())
print("Minimum reviews:", df["review_count_parsed"].min())

# 8. Correlation analysis
print("\n6. CORRELATION MATRIX")
print(df[numeric_columns].corr().round(2))

# 9. Save statistical report
output_path = Path("data/processed/statistical_report.txt")
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", encoding="utf-8") as file:
    file.write("BOOK POPULARITY - STATISTICAL ANALYSIS\n\n")
    file.write(str(df[numeric_columns].describe().round(2)))
    file.write("\n\nPopularity distribution:\n")
    file.write(str(df["overall_label"].value_counts()))
    file.write("\n\nAverage reviews by popularity:\n")
    file.write(str(
        df.groupby("overall_label")["review_count_parsed"].mean()
    ))
    file.write("\n\nCorrelation matrix:\n")
    file.write(str(df[numeric_columns].corr().round(2)))

print("\nStatistical analysis completed!")
print("Report saved to:", output_path)

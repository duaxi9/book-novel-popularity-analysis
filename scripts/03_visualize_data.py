
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. LOAD CLEANED DATASET
# ==========================================

file_path = Path("data/processed/books_cleaned.csv")
results_path = Path("results")

results_path.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(file_path)

# Convert columns to numeric
numeric_columns = [
    "Rating",
    "Num Ratings",
    "Num Reviews",
    "Number of pages",
    "Year of publication",
    "Price"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

sns.set_theme(style="whitegrid")

print("=" * 50)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 50)

print("\nDataset shape:", df.shape)

# ==========================================
# 2. GENERAL STATISTICS
# ==========================================

print("\nAverage book rating:")
print(round(df["Rating"].mean(), 2))

print("\nMost common categories:")
print(df["Category"].value_counts().head(10))

print("\nTop 10 most popular books:")
print(
    df.nlargest(10, "Num Ratings")[
        ["Title", "Author", "Rating", "Num Ratings"]
    ].to_string(index=False)
)

# ==========================================
# 3. GRAPH 1: BOOKS BY CATEGORY
# ==========================================

plt.figure(figsize=(12, 6))

category_counts = df["Category"].value_counts().head(10)

sns.barplot(
    x=category_counts.values,
    y=category_counts.index
)

plt.title("Top 10 Categories by Number of Books")
plt.xlabel("Number of Books")
plt.ylabel("Category")

plt.tight_layout()
plt.savefig(results_path / "01_books_by_category.png", dpi=300)
plt.show()

# ==========================================
# 4. GRAPH 2: DISTRIBUTION OF RATINGS
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    df["Rating"].dropna(),
    bins=20,
    kde=True
)

plt.title("Distribution of Book Ratings")
plt.xlabel("Average Rating")
plt.ylabel("Number of Books")

plt.tight_layout()
plt.savefig(results_path / "02_rating_distribution.png", dpi=300)
plt.show()

# ==========================================
# 5. GRAPH 3: MOST POPULAR BOOKS
# ==========================================

top_books = df.nlargest(10, "Num Ratings").sort_values(
    "Num Ratings", ascending=True
)

plt.figure(figsize=(12, 7))

sns.barplot(
    data=top_books,
    x="Num Ratings",
    y="Title"
)

plt.title("Top 10 Most Popular Books")
plt.xlabel("Number of Ratings")
plt.ylabel("Book Title")

plt.tight_layout()
plt.savefig(results_path / "03_top_popular_books.png", dpi=300)
plt.show()

# ==========================================
# 6. GRAPH 4: RATING VS POPULARITY
# ==========================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Rating",
    y="Num Ratings",
    hue="Category",
    legend=False,
    alpha=0.7
)

plt.yscale("log")

plt.title("Average Rating vs Book Popularity")
plt.xlabel("Average Rating")
plt.ylabel("Number of Ratings (Log Scale)")

plt.tight_layout()
plt.savefig(results_path / "04_rating_vs_popularity.png", dpi=300)
plt.show()

# ==========================================
# 7. GRAPH 5: NUMBER OF PAGES VS POPULARITY
# ==========================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Number of pages",
    y="Num Ratings",
    alpha=0.7
)

plt.yscale("log")

plt.title("Book Length vs Popularity")
plt.xlabel("Number of Pages")
plt.ylabel("Number of Ratings (Log Scale)")

plt.tight_layout()
plt.savefig(results_path / "05_pages_vs_popularity.png", dpi=300)
plt.show()

# ==========================================
# 8. GRAPH 6: PUBLICATION YEAR
# ==========================================

year_counts = (
    df["Year of publication"]
    .dropna()
    .astype(int)
    .value_counts()
    .sort_index()
)

plt.figure(figsize=(12, 6))

plt.plot(
    year_counts.index,
    year_counts.values,
    marker="o"
)

plt.title("Number of Books by Publication Year")
plt.xlabel("Publication Year")
plt.ylabel("Number of Books")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig(results_path / "06_books_by_year.png", dpi=300)
plt.show()

# ==========================================
# 9. CORRELATION ANALYSIS
# ==========================================

correlation_columns = [
    "Rating",
    "Num Ratings",
    "Num Reviews",
    "Number of pages",
    "Year of publication",
    "Price"
]

correlation = df[correlation_columns].corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Between Numerical Variables")

plt.tight_layout()
plt.savefig(results_path / "07_correlation_heatmap.png", dpi=300)
plt.show()

# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 50)
print("EDA COMPLETED SUCCESSFULLY!")
print("=" * 50)

print("\nTotal books:", len(df))
print("Average rating:", round(df["Rating"].mean(), 2))
print("Average number of ratings:", round(df["Num Ratings"].mean(), 2))

print("\nAll graphs saved in the results folder!")

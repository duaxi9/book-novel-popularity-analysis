
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import ast
from pathlib import Path

print("=" * 50)
print("BOOK POPULARITY - DATA VISUALIZATION")
print("=" * 50)

# 1. Load cleaned dataset
df = pd.read_csv("data/processed/books_cleaned.csv")

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Create results folder
output_folder = Path("results")
output_folder.mkdir(parents=True, exist_ok=True)

# Visualization style
sns.set_theme(style="whitegrid")


# --------------------------------------------------
# 1. BOOKS BY GENRE
# --------------------------------------------------

all_genres = []

for value in df["genres"].dropna().astype(str):
    try:
        parsed = ast.literal_eval(value)

        if isinstance(parsed, list):
            all_genres.extend(parsed)
        else:
            all_genres.extend(value.split(","))

    except (ValueError, SyntaxError):
        all_genres.extend(value.split(","))

genre_counts = (
    pd.Series(all_genres)
    .str.strip()
    .value_counts()
    .head(10)
)

plt.figure(figsize=(10, 6))
sns.barplot(x=genre_counts.values, y=genre_counts.index)

plt.title("Top 10 Book Genres")
plt.xlabel("Number of Books")
plt.ylabel("Genre")
plt.tight_layout()

plt.savefig(output_folder / "01_books_by_genre.png")
plt.close()


# --------------------------------------------------
# 2. BOOKS BY PUBLICATION YEAR
# --------------------------------------------------

df["publication_year"] = pd.to_datetime(
    df["date_published"],
    errors="coerce"
).dt.year

year_counts = (
    df["publication_year"]
    .value_counts()
    .sort_index()
)

plt.figure(figsize=(12, 6))
year_counts.plot(kind="line", marker="o")

plt.title("Books by Publication Year")
plt.xlabel("Publication Year")
plt.ylabel("Number of Books")
plt.tight_layout()

plt.savefig(output_folder / "02_books_by_year.png")
plt.close()


# --------------------------------------------------
# 3. BOOKS BY REVIEW CLASSIFICATION
# --------------------------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="overall_label",
    order=df["overall_label"].value_counts().index
)

plt.title("Books by Critics' Review Classification")
plt.xlabel("Review Classification")
plt.ylabel("Number of Books")
plt.tight_layout()

plt.savefig(output_folder / "03_books_by_classification.png")
plt.close()


# --------------------------------------------------
# 4. DISTRIBUTION OF CRITICS' REVIEWS
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    df["review_count_parsed"].dropna(),
    bins=20,
    kde=True
)

plt.title("Distribution of Critics' Reviews per Book")
plt.xlabel("Number of Reviews")
plt.ylabel("Number of Books")
plt.tight_layout()

plt.savefig(output_folder / "04_reviews_distribution.png")
plt.close()


# --------------------------------------------------
# 5. AVERAGE REVIEWS BY CLASSIFICATION
# --------------------------------------------------

average_reviews = (
    df.groupby("overall_label")["review_count_parsed"]
    .mean()
    .sort_values()
)

plt.figure(figsize=(8, 5))

sns.barplot(
    x=average_reviews.index,
    y=average_reviews.values
)

plt.title("Average Number of Reviews by Classification")
plt.xlabel("Review Classification")
plt.ylabel("Average Number of Reviews")
plt.tight_layout()

plt.savefig(output_folder / "05_average_reviews.png")
plt.close()


# --------------------------------------------------
# 6. CRITICS' MEAN SCORES DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    df["mean_score"].dropna(),
    bins=20,
    kde=True
)

plt.title("Distribution of Critics' Mean Scores")
plt.xlabel("Mean Score")
plt.ylabel("Number of Books")
plt.tight_layout()

plt.savefig(output_folder / "06_mean_scores.png")
plt.close()


# --------------------------------------------------
# 7. CRITICS' REVIEWS BY TYPE
# --------------------------------------------------

review_columns = [
    "n_rave",
    "n_positive",
    "n_mixed",
    "n_pan"
]

review_totals = df[review_columns].sum()

plt.figure(figsize=(9, 5))

sns.barplot(
    x=review_totals.index,
    y=review_totals.values
)

plt.title("Total Critics' Reviews by Type")
plt.xlabel("Review Type")
plt.ylabel("Total Number of Reviews")

plt.xticks(
    ticks=range(4),
    labels=["Rave", "Positive", "Mixed", "Pan"]
)

plt.tight_layout()

plt.savefig(output_folder / "07_critics_review_types.png")
plt.close()


# --------------------------------------------------
# 8. TOP 10 MOST REVIEWED BOOKS
# --------------------------------------------------

top_books = df.nlargest(
    10,
    "review_count_parsed"
)

plt.figure(figsize=(12, 7))

sns.barplot(
    data=top_books,
    x="review_count_parsed",
    y="title"
)

plt.title("Top 10 Most Reviewed Books")
plt.xlabel("Number of Critics' Reviews")
plt.ylabel("Book Title")
plt.tight_layout()

plt.savefig(output_folder / "08_top_reviewed_books.png")
plt.close()


# --------------------------------------------------
# FINAL RESULTS
# --------------------------------------------------

print("\n" + "=" * 50)
print("VISUALIZATION COMPLETED SUCCESSFULLY!")
print("=" * 50)

print("\n8 visualizations have been created.")

print("\nResults saved in:")
print(output_folder.resolve())

print("\nGenerated files:")

for file in sorted(output_folder.glob("*.png")):
    print("-", file.name)

print("\nAll done!")

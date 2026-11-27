
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("=" * 55)
print("MACHINE LEARNING - BOOK POPULARITY PREDICTION")
print("=" * 55)

# 1. Load dataset
df = pd.read_csv("data/processed/books_cleaned.csv")

# 2. Prepare target
df["overall_label"] = df["overall_label"].astype("string").str.strip().str.lower()

df = df.dropna(subset=["overall_label", "title"]).copy()

# Remove classes with fewer than 2 records
counts = df["overall_label"].value_counts()
df = df[df["overall_label"].isin(counts[counts >= 2].index)].copy()

# 3. Prepare features
df["publication_year"] = pd.to_datetime(
    df["date_published"], errors="coerce"
).dt.year

df["review_count_parsed"] = pd.to_numeric(
    df["review_count_parsed"], errors="coerce"
)

df["genres"] = df["genres"].fillna("Unknown")
df["description"] = df["description"].fillna("")
df["author"] = df["author"].fillna("Unknown")
df["publisher"] = df["publisher"].fillna("Unknown")

X = df[
    [
        "genres",
        "author",
        "publisher",
        "publication_year",
        "review_count_parsed",
        "description"
    ]
]

y = df["overall_label"]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Preprocessing
categorical_features = ["genres", "author", "publisher"]
numeric_features = ["publication_year", "review_count_parsed"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        ),
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "description",
            TfidfVectorizer(max_features=1000, stop_words="english"),
            "description"
        )
    ]
)

# 6. Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42, class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}

results = []
best_accuracy = -1
best_model = None
best_name = ""

# 7. Train and evaluate
for name, classifier in models.items():

    print("\nTraining:", name)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    results.append({
        "Model": name,
        "Accuracy": accuracy
    })

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_name = name

# 8. Save results and best model
results_df = pd.DataFrame(results)
print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

Path("models").mkdir(exist_ok=True)

import joblib

joblib.dump(best_model, "models/book_popularity_model.pkl")

results_df.to_csv(
    "data/processed/model_comparison.csv",
    index=False
)

print("\nBest model:", best_name)
print("Best accuracy:", round(best_accuracy * 100, 2), "%")
print("Model saved successfully!")

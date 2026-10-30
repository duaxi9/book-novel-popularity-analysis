
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# 1. Load the cleaned dataset
df = pd.read_csv("data/processed/books_cleaned.csv")

# 2. Prepare the target: popularity
df["Num Ratings"] = pd.to_numeric(df["Num Ratings"], errors="coerce")

low = df["Num Ratings"].quantile(0.25)
high = df["Num Ratings"].quantile(0.75)

df["Popularity"] = pd.cut(
    df["Num Ratings"],
    bins=[-np.inf, low, high, np.inf],
    labels=["Low", "Medium", "High"],
    include_lowest=True
)

# 3. Model A: use book information available without reader feedback
features = [
    "Category",
    "Year of publication",
    "Number of pages",
    "Price"
]

X = df[features]
y = df["Popularity"]

valid = y.notna()
X = X.loc[valid]
y = y.loc[valid]

# 4. Preprocess numerical and categorical columns
categorical_features = ["Category"]
numerical_features = [
    "Year of publication",
    "Number of pages",
    "Price"
]

preprocessor = ColumnTransformer([
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features),

    ("numerical", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numerical_features)
])

# 5. Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 6. Train and evaluate three models
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, random_state=42, class_weight="balanced"
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        random_state=42,
        class_weight="balanced"
    )
}

results = []

for name, classifier in models.items():
    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", classifier)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results.append({
        "Model": name,
        "Accuracy": accuracy
    })

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)
    print("Accuracy:", round(accuracy, 3))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

# 7. Compare the models
results_df = pd.DataFrame(results).sort_values(
    by="Accuracy", ascending=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# 8. Save the best model
best_name = results_df.iloc[0]["Model"]
best_classifier = models[best_name]

best_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", best_classifier)
])

best_pipeline.fit(X, y)

Path("models").mkdir(exist_ok=True)

import joblib
joblib.dump(best_pipeline, "models/book_popularity_model.pkl")

results_df.to_csv("results/model_comparison.csv", index=False)

print("\nBest model:", best_name)
print("Model saved to models/book_popularity_model.pkl")

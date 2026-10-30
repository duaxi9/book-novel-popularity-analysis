
import pandas as pd
import joblib
from pathlib import Path

# 1. Load the trained Random Forest model
model_path = Path("models/book_popularity_model.pkl")

if not model_path.exists():
    raise FileNotFoundError(
        "Model not found. Run scripts/05_train_model.py first."
    )

model = joblib.load(model_path)

print("=" * 50)
print("       BOOK POPULARITY PREDICTION")
print("=" * 50)

# 2. Enter information about a new book
category = input("Enter the book category (e.g. art, fiction): ").strip()

year = float(input("Enter the publication year (e.g. 2024): "))
pages = float(input("Enter the number of pages (e.g. 342): "))
price = float(input("Enter the book price (e.g. 14.99): "))

# 3. Prepare the information in the same format used for training
new_book = pd.DataFrame([{
    "Category": category,
    "Year of publication": year,
    "Number of pages": pages,
    "Price": price
}])

# 4. Predict popularity
prediction = model.predict(new_book)[0]

# 5. Display the result
print("\n" + "=" * 50)
print("             PREDICTION RESULT")
print("=" * 50)

print("Book category:", category)
print("Publication year:", int(year))
print("Number of pages:", int(pages))
print("Price:", price)

print("\nPredicted popularity:", prediction)

if prediction == "High":
    print("This book is predicted to have HIGH popularity.")
elif prediction == "Medium":
    print("This book is predicted to have MEDIUM popularity.")
else:
    print("This book is predicted to have LOW popularity.")

# 6. Display prediction probabilities
probabilities = model.predict_proba(new_book)[0]
classes = model.classes_

print("\nPrediction probabilities:")
for class_name, probability in zip(classes, probabilities):
    print(f"{class_name}: {probability * 100:.2f}%")

print("\nPrediction completed!")

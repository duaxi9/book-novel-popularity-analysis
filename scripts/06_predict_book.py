
import pandas as pd
import joblib

print("=" * 50)
print("BOOK CRITICS' REVIEW LABEL PREDICTION")
print("=" * 50)


model = joblib.load("models/book_popularity_model.pkl")


print("\nEnter the book information:\n")

genre = input("Genre (example: Fiction): ")
author = input("Author: ")
publisher = input("Publisher: ")

year = int(input("Publication year: "))
reviews = int(input("Number of critics' reviews: "))

description = input("Book description: ")


new_book = pd.DataFrame([{
    "genres": genre,
    "author": author,
    "publisher": publisher,
    "publication_year": year,
    "review_count_parsed": reviews,
    "description": description
}])


prediction = model.predict(new_book)[0]


print("\n" + "=" * 50)
print("PREDICTION RESULT")
print("=" * 50)

print("Predicted critics' review label:", prediction.upper())

if hasattr(model, "predict_proba"):
    probabilities = model.predict_proba(new_book)[0]

    print("\nPrediction probabilities:")
    for label, probability in zip(model.classes_, probabilities):
        print(f"{label}: {probability * 100:.2f}%")

print("\nPrediction completed!")

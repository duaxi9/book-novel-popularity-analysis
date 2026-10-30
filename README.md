
# Book and Novel Popularity Analysis and Prediction

## Project Description
This project uses Data Analysis and Machine Learning to study book popularity and predict whether a book will have Low, Medium, or High popularity.

## Research Question
Can we predict the popularity of a book based on its characteristics?

## Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Visual Studio Code

## Project Structure
- data/raw: Original dataset
- data/processed: Cleaned dataset
- scripts: Python analysis and machine learning scripts
- models: Trained machine learning model
- results: Graphs and analysis results

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the scripts in order:

1. python scripts/01_explore_data.py
2. python scripts/02_clean_data.py
3. python scripts/03_visualize_data.py
4. python scripts/04_statistical_analysis.py
5. python scripts/05_train_model.py
6. python scripts/06_predict_book.py

## Best Model
Random Forest achieved 76.15% accuracy on the test dataset.

## Conclusion
The project demonstrates how book characteristics can be analyzed and used to predict popularity categories using Machine Learning.


import subprocess
import sys
from pathlib import Path

# Main project directory
PROJECT_DIR = Path(__file__).resolve().parent

# Python scripts in execution order
scripts = [
    "01_explore_data.py",
    "02_clean_data.py",
    "03_visualize_data.py",
    "04_statistical_analysis.py",
    "05_train_model.py"
]

def run_script(script_name):
    script_path = PROJECT_DIR / "scripts" / script_name

    print("\n" + "=" * 60)
    print(f"RUNNING: {script_name}")
    print("=" * 60)

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_DIR
    )

    if result.returncode != 0:
        print(f"\nERROR: {script_name} did not finish successfully.")
        sys.exit(result.returncode)

    print(f"\nSUCCESS: {script_name} completed!")

def main():
    print("=" * 60)
    print("BOOK AND NOVEL POPULARITY ANALYSIS AND PREDICTION")
    print("=" * 60)

    for script in scripts:
        run_script(script)

    print("\n" + "=" * 60)
    print("PROJECT ANALYSIS COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    print("\nTo predict a new book, run:")
    print("python scripts/06_predict_book.py")

if __name__ == "__main__":
    main()

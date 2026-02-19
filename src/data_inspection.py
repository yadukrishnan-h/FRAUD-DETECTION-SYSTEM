import pandas as pd
import numpy as np

def inspect_data(filepath):
    """
    Load and inspect the dataset.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return

    print("Dataset Shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nClass Distribution:")
    print(df['Class'].value_counts())
    print("\nClass Imbalance Ratio:")
    print(f"Fraud: {(df['Class'] == 1).sum() / len(df) * 100:.2f}%")
    print(f"Legitimate: {(df['Class'] == 0).sum() / len(df) * 100:.2f}%")

    print("\nBasic Statistics:")
    print(df.describe())

if __name__ == "__main__":
    # Placeholder path, user will need to valid path
    import sys
    if len(sys.argv) > 1:
        inspect_data(sys.argv[1])
    else:
        print("Usage: python src/data_inspection.py <path_to_csv>")

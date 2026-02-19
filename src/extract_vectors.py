import pandas as pd
import numpy as np
import os

def extract_vectors():
    data_path = os.path.join(os.path.dirname(__file__), 'data/creditcard.csv')
    df = pd.read_csv(data_path)
    
    # Same seed as verify_system for consistency
    fraud_samples = df[df['Class'] == 1].sample(n=3, random_state=42)
    
    scenarios = ["Identity Theft", "Large Transfer", "Suspicious Digital Goods"]
    
    print("\n# COPY PASTE THESE LISTS INTO APP.PY\n")
    
    for (idx, row), name in zip(fraud_samples.iterrows(), scenarios):
        v_feat = [round(row[f'V{i}'], 4) for i in range(1, 29)]
        print(f"# Scenario: {name}")
        print(f"amount = {row['Amount']}")
        print(f"time = {row['Time']}")
        print(f"v_feat = {v_feat}")
        print("-" * 20)

if __name__ == "__main__":
    extract_vectors()

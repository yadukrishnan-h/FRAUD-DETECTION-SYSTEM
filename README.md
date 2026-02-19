# Fraud Detection System

A hybrid deep learning and anomaly detection system for real-time fraudulent transaction identification.

## Project Structure

- `notebooks/`: Jupyter notebooks for data exploration and model development.
- `src/`: Core Python modules for preprocessing, models, and comprehensive evaluation.
- `fraud_detection_app/`: Streamlit web application.
- `tests/`: Unit and verification tests.

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify Installation**
   ```bash
   python tests/test_imports.py
   ```

3. **Run Web App**
   ```bash
   cd fraud_detection_app
   streamlit run app.py
   ```

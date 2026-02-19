# Fraud Detection System Project Report

## Abstract
This project presents a hybrid deep learning and anomaly detection system for detecting fraudulent credit card transactions in real-time. The system employs five complementary machine learning models: XGBoost (supervised), LSTM (temporal sequences), Autoencoder (unsupervised anomaly detection), Isolation Forest (isolation-based anomaly), and One-Class SVM (boundary-based anomaly). The ensemble approach combines these models through weighted averaging to produce robust fraud risk scores.

## 1. Introduction
### 1.1 Problem Statement
Credit card fraud costs financial institutions billions annually. Traditional systems often suffer from high false positive rates.

### 1.2 Objectives
- Develop multi-model ensemble for fraud detection.
- Implement near real-time inference via web application.
- Provide explainable predictions using SHAP.

## 2. Methodology
### 2.1 Architecture
The system uses a weighted ensemble of:
1. **XGBoost**: For high-performance supervised classification.
2. **LSTM**: To capture temporal patterns in transaction sequences.
3. **Autoencoder**: To detect anomalies via reconstruction error.
4. **Isolation Forest**: For efficient outlier detection.
5. **One-Class SVM**: For robustness against novel fraud patterns.

### 2.2 Preprocessing
- **Robust Scaling**: Applied to Amount and Time to handle outliers.
- **SMOTE**: Applied only to training data to address class imbalance (0.17% fraud).
- **Sequence Creation**: Rolling window approach for LSTM input.

## 3. Implementation
The project is structured with a modular `src` directory containing:
- `preprocessing.py`: Data transformation logic.
- `models/`: Definitions for all 5 models.
- `evaluation.py`: Custom metrics (AUPRC, F1).
- `explainability.py`: SHAP integration.

A **Streamlit** web application (`fraud_detection_app/`) provides an interactive dashboard for monitoring and analysis.

## 4. Evaluation Strategy
Given the class imbalance, Accuracy is not a valid metric. We focus on:
- **AUPRC (Area Under Precision-Recall Curve)**: The primary metric.
- **Precision**: To minimize false positives (customer friction).
- **Recall**: To minimize false negatives (fraud loss).

## 5. Conclusion
The implemented system provides a robust, scalable foundation for fraud detection, combining the strengths of supervised and unsupervised learning.

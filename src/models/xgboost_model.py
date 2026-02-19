import xgboost as xgb
import joblib

def build_xgboost_model(scale_pos_weight=None):
    """
    Build XGBoost model.
    scale_pos_weight: ratio of negative/positive (legit/fraud) if not using SMOTE,
                      or 1.0 if using balanced SMOTE data.
    """
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        n_estimators=100,
        random_state=42,
        tree_method='hist'  # Efficient for large datasets
    )
    return model

def train_xgboost(X_train, y_train):
    model = build_xgboost_model()
    model.fit(X_train, y_train)
    return model

def save_model(model, filepath):
    joblib.dump(model, filepath)

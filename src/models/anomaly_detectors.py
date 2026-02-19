from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
import joblib

def train_isolation_forest(X_train, contamination=0.05):
    """
    Train Isolation Forest
    """
    iso_forest = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=100
    )
    iso_forest.fit(X_train)
    return iso_forest

def train_ocsvm(X_train_legit, nu=0.05):
    """
    Train One-Class SVM on legitimate transactions
    """
    ocsvm = OneClassSVM(
        kernel='rbf',
        gamma='auto',
        nu=nu
    )
    ocsvm.fit(X_train_legit)
    return ocsvm

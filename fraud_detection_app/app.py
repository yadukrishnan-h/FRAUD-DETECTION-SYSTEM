import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import plotly.graph_objects as go
import sys
import os

# Add parent directory to path to import src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing import preprocess_transaction, create_sequences

# Page configuration
st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)



# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .alert-high {
        background-color: #ffcccc;
        border-left: 4px solid #cc0000;
        padding: 15px;
        border-radius: 5px;
    }
    .alert-medium {
        background-color: #fff3cd;
        border-left: 4px solid #ff9800;
        padding: 15px;
        border-radius: 5px;
    }
    .alert-low {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
        padding: 15px;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to predict
def predict_fraud_ensemble(transaction, models):
    """
    Unified prediction across all models
    """
    # 1. XGBoost
    try:
        xgb_proba = models['xgboost'].predict_proba(transaction)[0][1]
    except Exception as e:
        st.warning(f"XGBoost Error: {e}")
        xgb_proba = 0.0
        
    # 2. LSTM
    try:
        # Create sequence by padding/replicating if needed
        # transaction is (1, 30)
        # We need (1, 5, 30)
        seq = np.tile(transaction, (5, 1)).reshape(1, 5, 30)
        lstm_proba = models['lstm'].predict(seq, verbose=0)[0][0]
    except Exception as e:
        lstm_proba = 0.0

    # 3. Autoencoder
    try:
        ae_pred = models['autoencoder'].predict(transaction, verbose=0)
        ae_error = np.mean(np.power(transaction - ae_pred, 2))
        threshold = models.get('ae_threshold', 0.1)
        # Sigmoid transform
        ae_proba = 1 / (1 + np.exp(-(ae_error - threshold) / (threshold/5.0)))
    except Exception as e:
        ae_proba = 0.0

    # 4. Isolation Forest
    try:
        iso_score = models['isolation_forest'].score_samples(transaction)[0]
        iso_proba = 1 / (1 + np.exp(-iso_score))
    except Exception as e:
        iso_proba = 0.0

    # 5. One-Class SVM
    try:
        ocsvm_score = models['ocsvm'].decision_function(transaction)[0]
        ocsvm_proba = 1 / (1 + np.exp(-ocsvm_score))
    except Exception as e:
        ocsvm_proba = 0.0
    
    # Ensemble
    fraud_score = (
        0.40 * xgb_proba +
        0.25 * lstm_proba +
        0.20 * ae_proba +
        0.10 * iso_proba +
        0.05 * ocsvm_proba
    )
    
    return fraud_score, {
        'xgboost': xgb_proba,
        'lstm': lstm_proba,
        'autoencoder': ae_proba,
        'isolation_forest': iso_proba,
        'ocsvm': ocsvm_proba
    }

# Load models (cached)
@st.cache_resource
def load_models_artifacts():
    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../models'))
    models = {}
    
    try:
        models['xgboost'] = joblib.load(os.path.join(models_dir, 'xgboost_model.pkl'))
        models['lstm'] = tf.keras.models.load_model(os.path.join(models_dir, 'lstm_model.keras'))
        models['autoencoder'] = tf.keras.models.load_model(os.path.join(models_dir, 'autoencoder.keras'))
        models['isolation_forest'] = joblib.load(os.path.join(models_dir, 'isolation_forest.pkl'))
        models['ocsvm'] = joblib.load(os.path.join(models_dir, 'ocsvm.pkl'))
        models['scaler'] = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        models['ae_threshold'] = np.load(os.path.join(models_dir, 'ae_threshold.npy'))
    except FileNotFoundError as e:
        st.error(f"Error loading models: {e}. Please run the training pipeline first.")
        return {}
        
    return models

models = load_models_artifacts()

# Sidebar
st.sidebar.title("🛡️ FraudGuard AI")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Dashboard", "⚡ Real-time Inference", "📁 Batch Analysis", "🔌 API Docs", "ℹ️ Architecture"]
)
st.sidebar.markdown("---")
st.sidebar.info("System Status: **Active** v2.0")

if page == "🏠 Dashboard":
    st.title("Dashboard")
    
    # Dynamic Metrics (mocked for demo, ideally loaded from evaluation logs)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Models Active", f"{len(models)}", "✓ Online")
    col1.metric("Models Active", f"{len(models)}", "✓ Online")
    col2.metric("System Status", "Ready", "🟢")
    col3.metric("Architecture", "Hybrid", "5 Models")
    col4.metric("Latency", "<200ms", "⚡ Fast")
    
    st.markdown("---")
    
    c1, c2 = st.columns([2, 1])
    
    with c1:
        st.subheader("Real-time Transaction Monitor")
        # specific chart logic
        fig = go.Figure(data=[go.Bar(x=['Legitimate', 'Fraud'], y=[284315, 492], marker_color=['#2ecc71', '#e74c3c'])])
        fig.update_layout(title="Dataset Distribution (Log Scale)", xaxis_title="Class", yaxis_title="Count", yaxis_type="log")
        st.plotly_chart(fig, use_container_width=True)
        
    with c2:
        st.subheader("Model Contributions")
        # Donut chart
        labels = ['XGBoost', 'LSTM', 'Autoencoder', 'IsoForest', 'SVM']
        values = [40, 25, 20, 10, 5]
        fig_donut = go.Figure(data=[go.Pie(labels=labels, values=values, hole=.3)])
        fig_donut.update_layout(margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(fig_donut, use_container_width=True)

elif page == "⚡ Real-time Inference":
    st.title("Single Transaction Analysis")
    
    if not models:
        st.error("Models not loaded. Please run the training pipeline.")
    else: 
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown("### 📝 Input Configuration")
            input_method = st.radio("Select Input Source", ["Pre-loaded Scenarios", "Manual Parameter Tuning"], index=0)
            
            # Initialization
            amount = 0.0
            time = 0.0
            v_feat = [0.0] * 28

            if input_method == "Manual Parameter Tuning":
                 amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=100.0)
                 time = st.number_input("Time Elapsed (s)", min_value=0.0, value=0.0)
                 st.write("Principal Components (V1-V28)")
                 with st.expander("Expand Feature Vectors", expanded=False):
                     vc1, vc2, vc3, vc4 = st.columns(4)
                     for i in range(1, 29):
                         col = [vc1, vc2, vc3, vc4][(i-1)%4]
                         v_feat[i-1] = col.number_input(f"V{i}", value=0.0, key=f"v{i}")
            
            else:
                 scenario = st.selectbox("Choose Scenario", [
                     "✅ Standard Purchase (Coffee Shop)",
                     "✅ High Value Tech Purchase (Legit)",
                     "⚠️ Digital Goods (Suspicious V4)",
                     "🚨 Identity Theft Pattern (V14 Outlier)",
                     "🚨 Micro-Transaction Attack (V10/V12)",
                     "🚨 Large Transfer Anomaly"
                 ])
                 
                 if "Standard Purchase" in scenario:
                     amount = 4.50
                     time = 45000
                     v_feat = [0.1] * 28 # Static for stability
                 elif "High Value Tech" in scenario:
                     amount = 1999.99
                     time = 36000
                     v_feat = [0.1] * 28
                     v_feat[2] = 1.2 # V3
                 elif "Digital Goods" in scenario:
                     amount = 15.00
                     time = 12000
                     v_feat = [0.0]*28
                     v_feat[3] = 2.5 # V4 slightly high
                 elif "Identity Theft" in scenario:
                     amount = 99.99
                     time = 28692.0
                     v_feat = [-29.2003, 16.1557, -30.0137, 6.4767, -21.2258, -4.903, -19.7912, 19.1683, -3.6172, -7.8701, 4.0663, -5.6615, 1.293, -5.0798, -0.1265, -5.2445, -11.275, -4.6784, 0.6508, 1.7159, 1.8094, -2.1758, -1.3651, 0.1743, 2.1039, -0.2099, 1.2787, 0.3724]
                 elif "Micro-Transaction" in scenario:
                     amount = 1.00
                     time = 21662.0
                     v_feat = [-18.0186, 10.5586, -24.6677, 11.7862, -10.5647, -2.6457, -18.0235, 2.6937, -6.2195, -12.7448, 9.3181, -13.3779, 1.0219, -12.7843, -0.4511, -7.5514, -11.326, -4.7013, 0.5163, 1.0077, -2.3195, 0.9088, 1.3529, -1.0592, 0.1858, 0.687, 2.0781, -1.4295]
                 elif "Large Transfer" in scenario: # Actually Suspicious Digital Goods from extraction
                     amount = 0.00
                     time = 85285.0
                     v_feat = [-7.0303, 3.422, -9.5251, 5.2709, -4.0246, -2.8657, -6.9892, 3.7916, -4.6227, -8.4097, 6.309, -8.5768, 0.2467, -11.534, -0.3643, -5.4525, -11.8876, -3.5636, 0.876, 0.5457, 1.1034, -0.5419, 0.0369, -0.3555, 0.3536, 1.0425, 1.3595, -0.2722]
                 
                 st.success(f"Loaded Scenario: {scenario}")
                 st.metric("Amount", f"${amount:.2f}")

        with c2:
            st.markdown("### 📊 Live Analysis")
            if st.button("🚀 Analyze Transaction Risk", use_container_width=True):
                 # Prepare input
                 features = np.array(v_feat + [time, amount]).reshape(1, 30)
            
                 # Preprocess
                 # Note: preprocess_transaction expects (1, 30) with V1..V28,Time,Amount
                 # Our input `features` is exactly that sequence.
                 processed_transaction = preprocess_transaction(features, models['scaler'])
                 
                 # Predict
                 fraud_score, model_scores = predict_fraud_ensemble(processed_transaction, models)
                 
                 # Display
                 st.divider()
                 st.subheader("Analysis Results")
                 
                 if fraud_score > 0.75:
                     st.markdown('<div class="alert-high">🚨 <b>HIGH FRAUD RISK</b></div>', unsafe_allow_html=True)
                 elif fraud_score > 0.50:
                     st.markdown('<div class="alert-medium">⚠️ <b>MEDIUM FRAUD RISK</b></div>', unsafe_allow_html=True)
                 else:
                     st.markdown('<div class="alert-low">✅ <b>LOW FRAUD RISK</b></div>', unsafe_allow_html=True)
                 
                 c1, c2, c3 = st.columns(3)
                 c1.metric("Risk Score", f"{fraud_score:.2%}")
                 c2.metric("XGBoost Confidence", f"{model_scores['xgboost']:.2%}")
                 c3.metric("Anomaly Score", f"{model_scores['autoencoder']:.2%}")
                 
                 # Explainability
                 st.divider()
                 st.subheader("Why this decision?")
                 try:
                     import shap
                     import matplotlib.pyplot as plt
                     
                     # Setup specific explainer if not cached (simplified for demo)
                     # Ideally, we load a pre-computed explainer object
                     explainer = shap.TreeExplainer(models['xgboost'])
                     
                     # Feature names matching the training order [Time, V1..V28, Amount]
                     feature_names = ['Time_Scaled'] + [f'V{i}' for i in range(1, 29)] + ['Amount_Scaled']
                     
                     # Calculate SHAP values for this single instance (processed)
                     shap_values = explainer.shap_values(processed_transaction)
                     
                     st.write("Feature Contributing Factors (SHAP)")
                     fig, ax = plt.subplots()
                     shap.summary_plot(shap_values, processed_transaction, feature_names=feature_names, plot_type="bar", show=False)
                     st.pyplot(fig)
                     
                 except Exception as e:
                     st.warning(f"Could not generate explanation: {e}")

elif page == "📁 Batch Analysis":
    st.title("Batch Analysis")
    uploaded_file = st.file_uploader("Upload CSV", type=['csv'])
    if uploaded_file and models:
        df = pd.read_csv(uploaded_file)
        st.write(f"Loaded {len(df)} transactions.")
        if st.button("Process Batch"):
            # Simple processing loop (slow for big data but ok for demo)
            results = []
            progress = st.progress(0)
            for i in range(min(len(df), 100)): # Limit to 100 for demo speed
                row = df.iloc[i]
                # Assuming row matches V1..V28, Time, Amount
                # We need to extract them in correct order.
                # Let's try to grab by name if possible
                try:
                    # Robust Column Matching (Case Insensitive)
                    row_keys = {k.upper(): k for k in row.index}
                    
                    vs = []
                    for j in range(1, 29):
                        key = row_keys.get(f'V{j}')
                        if key: vs.append(row[key])
                        else: vs.append(0.0) # Default to 0 if missing
                        
                    t = row[row_keys.get('TIME', 'Time')] if 'TIME' in row_keys else 0.0
                    a = row[row_keys.get('AMOUNT', 'Amount')] if 'AMOUNT' in row_keys else 0.0
                    
                    features = np.array(vs + [t, a]).reshape(1, 30)
                    processed = preprocess_transaction(features, models['scaler'])
                    score, _ = predict_fraud_ensemble(processed, models)
                    results.append(score)
                except Exception as e:
                    st.error(f"Row {i} Error: {e}")
                    results.append(0.0)
                progress.progress((i+1)/min(len(df), 100))
            
            st.success("Batch processed (first 100).")
            st.line_chart(results)
            
            # Create downloadable CSV
            results_df = df.iloc[:100].copy()
            results_df['Fraud_Score'] = results
            results_df['Prediction'] = ['Fraud' if s > 0.5 else 'Legit' for s in results]
            
            csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download Results as CSV",
                data=csv,
                file_name='fraud_detection_results.csv',
                mime='text/csv'
            )

elif page == "🔌 API Docs":
    st.title("API Integration Guide")
    st.markdown("""
    ### 🔌 REST API Support
    The system exposes a FastAPI-compatible Endpoint for programmatic access.
    
    **Endpoint:** `POST /predict`
    
    **Request Body (JSON):**
    ```json
    {
      "Time": 45000,
      "Amount": 150.00,
      "V1": 0.5,
      ...
      "V28": -0.2
    }
    ```
    
    **How to start API Server:**
    ```bash
    uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
    ```
    """)

elif page == "ℹ️ Architecture":
    st.title("System Architecture")
    st.markdown("""
    ### 🏗️ Industrial Scale Fraud Detection
    
    #### Core Stack
    - **Frontend:** Streamlit with Custom CSS
    - **API:** FastAPI + Pydantic
    - **Modeling:** XGBoost + Keras (LSTM/Autoencoder)
    - **Explainability:** SHAP (Shapley Additive Explanations)
    
    #### Pipeline
    1. **Ingestion**: Raw Transaction Data
    2. **Preprocessing**: Robust Scaling + SMOTE (Train)
    3. **Ensemble Inference**: Weighted Vote of 5 Models
    4. **Decision**: Low/Medium/High Risk
    """)

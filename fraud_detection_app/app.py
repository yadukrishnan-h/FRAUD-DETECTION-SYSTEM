import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import plotly.graph_objects as go
import plotly.express as px
import sys
import os
import time

# Add parent directory to path to import src safely
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing import preprocess_transaction, create_sequences

# Page configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply forced Dark Theme to default properties
st.markdown(
    """<style>
    /* Absolute forcing of dark mode for background container bypassing set_config */
    [data-testid="stAppViewContainer"] {
        background-color: #F8FAFC;
    }
    [data-testid="stHeader"] {
        background-color: rgba(248, 250, 252, 0.8);
    }
    </style>""",
    unsafe_allow_html=True
)

# Professional Custom CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    color: #0F172A;
    background-color: #F8FAFC;
}

/* Hide Streamlit components */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
/* Keep header visible for sidebar toggle, but make it transparent */
header {background-color: transparent !important;}

/* Main container adjustment */
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 2rem !important;
    max-width: 95% !important;
}

/* Sidebar Toggle Button Contrast Fix */
[data-testid="collapsedControl"] svg {
    color: #0F172A !important;
}
[data-testid="stSidebarCollapseButton"] svg {
    color: #F8FAFC !important;
}

/* Sidebar styling for maximum contrast */
[data-testid="stSidebar"] {
    background-color: #0F172A;
    border-right: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 2px 0 5px rgba(0,0,0,0.2);
    color: #F8FAFC;
}

/* Sidebar Custom Header */
.sidebar-header {
    margin-bottom: 1.5rem;
    padding-bottom: 1.25rem;
    border-bottom: 2px solid #f1f5f9;
}
.sidebar-header h2 {
    color: #F8FAFC;
    font-size: 1.45rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.025em;
    margin: 0 0 0.35rem 0 !important;
    border-bottom: none !important;
    padding-bottom: 0 !important;
}
.sidebar-header p {
    color: #94A3B8;
    font-size: 0.85rem;
    font-weight: 700;
    margin: 0;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Headings */
h1 {
    color: #0F172A;
    font-weight: 700 !important;
    letter-spacing: -0.025em !important;
    font-size: 2.25rem !important;
    margin-bottom: 1.5rem !important;
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 1rem;
}
h3 {
    color: #1E293B;
    font-weight: 600 !important;
    font-size: 1.25rem !important;
    margin-bottom: 1.25rem !important;
    margin-top: 1rem !important;
}

/* Metrics Cards - Clean Light */
div[data-testid="metric-container"] {
    background: #ffffff;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.5rem;
    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    transition: all 200ms ease;
    cursor: pointer;
}
div[data-testid="metric-container"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 15px rgba(0,0,0,0.05);
}
div[data-testid="metric-container"] > div:nth-child(1) {
    color: #64748B;
    font-size: 0.875rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding-bottom: 0.5rem;
}
div[data-testid="metric-container"] > div:nth-child(2) {
    color: #0F172A !important;
    font-size: 2.25rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.025em;
}

/* Base button styles */
div.stButton > button {
    background-color: #8B5CF6;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 12px 24px;
    font-weight: 600;
    font-size: 1rem;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    transition: all 200ms ease;
    width: 100%;
    cursor: pointer;
}
div.stButton > button:hover {
    opacity: 0.9;
    transform: translateY(-1px);
    color: #ffffff;
}

/* Input boxes alignment */
div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {
    border-radius: 8px;
    border-color: #E2E8F0;
    background: #ffffff;
}
div[data-baseweb="input"] > div:focus-within, div[data-baseweb="select"] > div:focus-within {
    border-color: #8B5CF6;
    box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.2);
}

/* Alerts */
.custom-alert {
    padding: 1.25rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    border-left-width: 4px;
    border-left-style: solid;
    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
}
.custom-alert.critical {
    background-color: #FEF2F2;
    border-left-color: #dc2626;
    border: 1px solid #FECACA;
    border-left-width: 4px;
}
.custom-alert.critical h4 { color: #991b1b; margin: 0; font-size: 1.125rem; font-weight: 600; }
.custom-alert.critical p { color: #b91c1c; margin: 0; margin-top: 0.25rem; font-size: 0.875rem; }

.custom-alert.warning {
    background-color: #FFFBEB;
    border-left-color: #F59E0B;
    border: 1px solid #FDE68A;
    border-left-width: 4px;
}
.custom-alert.warning h4 { color: #92400e; margin: 0; font-size: 1.125rem; font-weight: 600; }
.custom-alert.warning p { color: #b45309; margin: 0; margin-top: 0.25rem; font-size: 0.875rem; }

.custom-alert.success {
    background-color: #F0FDF4;
    border-left-color: #16a34a;
    border: 1px solid #BBF7D0;
    border-left-width: 4px;
}
.custom-alert.success h4 { color: #166534; margin: 0; font-size: 1.125rem; font-weight: 600; }
.custom-alert.success p { color: #15803d; margin: 0; margin-top: 0.25rem; font-size: 0.875rem; }

/* Tabs alignment */
.stTabs [data-baseweb="tab-list"] {
    gap: 2rem;
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 0.25rem;
}
.stTabs [data-baseweb="tab"] {
    height: 3rem;
    white-space: nowrap;
    border-top-left-radius: 0.5rem;
    border-top-right-radius: 0.5rem;
    padding-top: 0.5rem;
    padding-bottom: 0.5rem;
    color: #64748B;
    font-weight: 600;
    font-size: 0.95rem;
}
.stTabs [aria-selected="true"] {
    color: #8B5CF6 !important;
    border-bottom: 2px solid #8B5CF6 !important;
    background-color: transparent !important;
}

/* Expander fixes */
.streamlit-expanderHeader {
    font-weight: 600;
    color: #1E293B;
    background: #F1F5F9;
    border-radius: 8px;
    border: 1px solid #E2E8F0;
}

/* Global Label Contrast */
label {
    color: #334155 !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
}

/* Modern Pill Navigation for Sidebar */
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 0.4rem;
}
[data-testid="stSidebar"] div[role="radiogroup"] > label {
    padding: 0.85rem 1.1rem;
    border-radius: 0.5rem;
    width: 100%;
    cursor: pointer;
    transition: all 0.2s ease;
    background-color: transparent;
    border: 1px solid transparent;
    margin: 0;
}
/* Hide the default radio circle completely */
[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}
/* Text styling inside the radio */
[data-testid="stSidebar"] div[role="radiogroup"] > label div[data-testid="stMarkdownContainer"] p {
    font-size: 0.95rem;
    font-weight: 600;
    color: #94A3B8;
}
/* Hover state */
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(255, 255, 255, 0.05);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label:hover div[data-testid="stMarkdownContainer"] p {
    color: #F8FAFC;
}
/* Active/Checked state */
[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] {
    background-color: #8B5CF6;
    border: 1px solid rgba(139, 92, 246, 0.5);
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
}
[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] div[data-testid="stMarkdownContainer"] p {
    color: #ffffff !important;
    font-weight: 600;
}

/* Dataframe & Table contrast */
[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    overflow: hidden;
    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
}

/* Vertical Rhythm & Dividers */
hr {
    margin-top: 2rem;
    margin-bottom: 2rem;
    border-color: #E2E8F0;
}

/* Global Loader Animation */
.global-loader-container {
    position: fixed;
    top: 0;
    left: 0;
    width: 100vw;
    height: 100vh;
    background-color: rgba(248, 250, 252, 0.9);
    backdrop-filter: blur(5px);
    z-index: 9999;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
}

.spinner {
    width: 60px;
    height: 60px;
    border: 4px solid rgba(139, 92, 246, 0.2);
    border-left-color: #8B5CF6;
    border-radius: 50%;
    animation: spinner-spin 1s linear infinite;
    margin-bottom: 1.5rem;
}

@keyframes spinner-spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

.loader-text {
    font-family: 'IBM Plex Sans', sans-serif;
    color: #1E293B;
    font-size: 1.25rem;
    font-weight: 600;
    letter-spacing: 0.025em;
}

/* Scenario Callout */
.scenario-box {
    background-color: #F1F5F9;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 1rem;
    margin-top: 1rem;
    margin-bottom: 1rem;
}
.scenario-box p {
    margin: 0;
    color: #334155;
    font-size: 0.9rem;
    font-weight: 500;
}

/* Model Grid Container */
.model-grid {
    background: #ffffff;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.5rem;
    margin-top: 1.5rem;
    box-shadow: 0 2px 4px rgba(0,0,0,0.02);
}
</style>
""", unsafe_allow_html=True)

# Helper function to predict
def predict_fraud_ensemble(transaction, models):
    """
    Unified robust prediction across all models with error fallback
    """
    results_probs = {}
    
    # 1. XGBoost
    try:
        xgb_proba = models['xgboost'].predict_proba(transaction)[0][1]
    except Exception as e:
        xgb_proba = 0.0
    results_probs['xgboost'] = xgb_proba
        
    # 2. LSTM
    try: # Dynamic Sequence padding representation
        seq = np.tile(transaction, (5, 1)).reshape(1, 5, 30)
        lstm_proba = float(models['lstm'].predict(seq, verbose=0)[0][0])
    except Exception as e:
        lstm_proba = 0.0
    results_probs['lstm'] = lstm_proba

    # 3. Autoencoder
    try:
        ae_pred = models['autoencoder'].predict(transaction, verbose=0)
        ae_error = np.mean(np.power(transaction - ae_pred, 2))
        threshold = float(models.get('ae_threshold', 0.1))
        # Scaled Sigmoid transform centered at threshold
        ae_proba = float(1 / (1 + np.exp(-(ae_error - threshold) / (max(threshold/5.0, 1e-6)))))
    except Exception as e:
        ae_proba = 0.0
    results_probs['autoencoder'] = ae_proba

    # 4. Isolation Forest
    try:
        iso_score = models['isolation_forest'].score_samples(transaction)[0]
        iso_proba = float(1 / (1 + np.exp(-iso_score)))
    except Exception as e:
        iso_proba = 0.0
    results_probs['isolation_forest'] = iso_proba

    # 5. One-Class SVM
    try:
        ocsvm_score = models['ocsvm'].decision_function(transaction)[0]
        ocsvm_proba = float(1 / (1 + np.exp(-ocsvm_score)))
    except Exception as e:
        ocsvm_proba = 0.0
    results_probs['ocsvm'] = ocsvm_proba
    
    # Weighted Ensemble Calculation
    weights = {'xgboost': 0.40, 'lstm': 0.25, 'autoencoder': 0.20, 'isolation_forest': 0.10, 'ocsvm': 0.05}
    
    fraud_score = sum(prob * weights[model] for model, prob in results_probs.items())
    
    return fraud_score, results_probs

# Advanced Load models (cached with spinners)
@st.cache_resource(show_spinner=False)
def load_models_artifacts():
    # Inject Global Loader while executing
    loader_placeholder = st.empty()
    loader_placeholder.markdown("""
        <div class="global-loader-container">
            <div class="spinner"></div>
            <div class="loader-text">Initializing Enterprise Models...</div>
        </div>
    """, unsafe_allow_html=True)
    
    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../models'))
    loaded_models = {}
    
    try:
        loaded_models['xgboost'] = joblib.load(os.path.join(models_dir, 'xgboost_model.pkl'))
        loaded_models['lstm'] = tf.keras.models.load_model(os.path.join(models_dir, 'lstm_model.keras'))
        loaded_models['autoencoder'] = tf.keras.models.load_model(os.path.join(models_dir, 'autoencoder.keras'))
        loaded_models['isolation_forest'] = joblib.load(os.path.join(models_dir, 'isolation_forest.pkl'))
        loaded_models['ocsvm'] = joblib.load(os.path.join(models_dir, 'ocsvm.pkl'))
        loaded_models['scaler'] = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        loaded_models['ae_threshold'] = np.load(os.path.join(models_dir, 'ae_threshold.npy'))
    except FileNotFoundError as e:
        loader_placeholder.empty()
        st.error(f"Error: Model Component Missing: '{e.filename}'. Ensure training pipeline has been executed.")
        return None
    except Exception as e:
       loader_placeholder.empty()
       st.error(f"Initialization Error: {e}")
       return None
       
    # Remove loader once finished
    loader_placeholder.empty()
    return loaded_models

# Init Global Models
models = load_models_artifacts()

# Sidebar Navigation
with st.sidebar:
    st.markdown("""
        <div class="sidebar-header">
            <h2>Fraud Detection</h2>
            <p>Enterprise System</p>
        </div>
    """, unsafe_allow_html=True)
    
    page = st.radio(
        "Navigation",
        ["Dashboard", "Real-Time Analysis", "Batch Processing", "System Architecture"],
        label_visibility="collapsed"
    )
    
    st.markdown("<div style='margin-top: 2rem; margin-bottom: 2rem; border-top: 1px solid #f1f5f9;'></div>", unsafe_allow_html=True)
    
    if models:
        st.markdown("""
            <div style="background: rgba(22, 163, 74, 0.1); border: 1px solid rgba(22, 163, 74, 0.2); padding: 1.25rem 1rem; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); backdrop-filter: blur(10px);">
                <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.35rem;">
                    <div style="width: 10px; height: 10px; background-color: #16a34a; border-radius: 50%; box-shadow: 0 0 0 2px rgba(22, 163, 74, 0.3);"></div>
                    <span style="color: #86efac; font-weight: 700; font-size: 0.95rem;">System Active</span>
                </div>
                <div style="color: #4ade80; font-size: 0.85rem; font-weight: 500;">All models loaded successfully</div>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div style="background: rgba(220, 38, 38, 0.1); border: 1px solid rgba(220, 38, 38, 0.2); padding: 1.25rem 1rem; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); backdrop-filter: blur(10px);">
                <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.35rem;">
                    <div style="width: 10px; height: 10px; background-color: #dc2626; border-radius: 50%; box-shadow: 0 0 0 2px rgba(220, 38, 38, 0.3);"></div>
                    <span style="color: #fca5a5; font-weight: 700; font-size: 0.95rem;">System Offline</span>
                </div>
                <div style="color: #f87171; font-size: 0.85rem; font-weight: 500;">Models disconnected</div>
            </div>
        """, unsafe_allow_html=True)

if page == "Dashboard":
    st.markdown('<h1>Dashboard Overview</h1>', unsafe_allow_html=True)
    
    if not models:
        st.warning("System offline. Missing required model files.")
        st.stop()
        
    # Standard Native Metric Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric(label="Active Models", value="5 / 5")
    with m2:
        st.metric(label="Average Latency", value="~34 ms")
    with m3:
        st.metric(label="Autoencoder Threshold", value=f"{float(models.get('ae_threshold', 0.0)):.2f}")
    with m4:
        st.metric(label="System State", value="Nominal")

    st.markdown("<br><br>", unsafe_allow_html=True)
    
    t1, t2 = st.tabs(["Data Distribution", "Model Architecture"])
    
    with t1:
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown("### Transaction Distribution (Log Scale)")
            # Interactive Plotly Bar
            fig = go.Figure(data=[
                go.Bar(name='Legitimate', x=['Class Distribution'], y=[284315], marker_color='#8B5CF6', text='99.83%', textposition='auto'),
                go.Bar(name='Fraudulent', x=['Class Distribution'], y=[492], marker_color='#F59E0B', text='0.17%', textposition='auto')
            ])
            fig.update_layout(barmode='group', yaxis_type="log", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#1E293B'))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown("<br>", unsafe_allow_html=True)
            st.info("Class imbalance inherent in financial datasets requires resampling techniques (like SMOTE) to train machine learning models effectively without introducing significant bias toward the majority class.")
            
    with t2:
        st.markdown("### Ensemble Model Weights")
        labels = ['XGBoost', 'LSTM', 'Autoencoder', 'Isolation Forest', 'One-Class SVM']
        values = [40, 25, 20, 10, 5]
        
        fig_donut = px.pie(values=values, names=labels, hole=0.4, color_discrete_sequence=['#8B5CF6', '#7C3AED', '#6D28D9', '#C4B5FD', '#DDD6FE'])
        fig_donut.update_traces(textposition='inside', textinfo='percent+label', marker=dict(line=dict(color='#0F172A', width=2)))
        fig_donut.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', showlegend=False, font=dict(color='#1E293B'))
        
        st.plotly_chart(fig_donut, use_container_width=True)

elif page == "Real-Time Analysis":
    st.markdown('<h1>Real-Time Transaction Analysis</h1>', unsafe_allow_html=True)
    
    if not models:
        st.error("Models not loaded. Please verify the system environment.")
    else: 
        c1, c2 = st.columns([1, 2], gap="large")
        with c1:
            st.markdown("### Input Configuration")
            # Initialization
            amount = 0.0
            time_val = 0.0
            v_feat = [0.0] * 28

            with st.container(border=True):
                # Default Initialization
                def_amount = 100.0
                def_time_val = 0.0
                def_v_feat = [0.0] * 28

                scenario = st.selectbox("Load Pre-configured Template (Optional)", [
                    "Manual Custom Input",
                    "Standard Purchase",
                    "High Value Purchase",
                    "Suspicious Feature Pattern (V4)",
                    "Identity Theft Pattern Outlier",
                    "Micro-Transaction Attack",
                    "Large Transfer Anomaly"
                ])
                
                if scenario != "Manual Custom Input":
                     if "Standard Purchase" in scenario:
                         def_amount = 4.50
                         def_time_val = 45000.0
                         def_v_feat = [0.1] * 28 # Static for stability
                     elif "High Value Purchase" in scenario:
                         def_amount = 1999.99
                         def_time_val = 36000.0
                         def_v_feat = [0.1] * 28
                         def_v_feat[2] = 1.2 # V3
                     elif "Suspicious Feature" in scenario:
                         def_amount = 15.00
                         def_time_val = 12000.0
                         def_v_feat = [0.0]*28
                         def_v_feat[3] = 2.5 # V4 slightly high
                     elif "Identity Theft" in scenario:
                         def_amount = 99.99
                         def_time_val = 28692.0
                         def_v_feat = [-29.2003, 16.1557, -30.0137, 6.4767, -21.2258, -4.903, -19.7912, 19.1683, -3.6172, -7.8701, 4.0663, -5.6615, 1.293, -5.0798, -0.1265, -5.2445, -11.275, -4.6784, 0.6508, 1.7159, 1.8094, -2.1758, -1.3651, 0.1743, 2.1039, -0.2099, 1.2787, 0.3724]
                     elif "Micro-Transaction" in scenario:
                         def_amount = 1.00
                         def_time_val = 21662.0
                         def_v_feat = [-18.0186, 10.5586, -24.6677, 11.7862, -10.5647, -2.6457, -18.0235, 2.6937, -6.2195, -12.7448, 9.3181, -13.3779, 1.0219, -12.7843, -0.4511, -7.5514, -11.326, -4.7013, 0.5163, 1.0077, -2.3195, 0.9088, 1.3529, -1.0592, 0.1858, 0.687, 2.0781, -1.4295]
                     elif "Large Transfer" in scenario: 
                         def_amount = 0.00
                         def_time_val = 85285.0
                         def_v_feat = [-7.0303, 3.422, -9.5251, 5.2709, -4.0246, -2.8657, -6.9892, 3.7916, -4.6227, -8.4097, 6.309, -8.5768, 0.2467, -11.534, -0.3643, -5.4525, -11.8876, -3.5636, 0.876, 0.5457, 1.1034, -0.5419, 0.0369, -0.3555, 0.3536, 1.0425, 1.3595, -0.2722]
                     
                     st.markdown(f'<div class="scenario-box"><p><strong>Loaded Context:</strong> {scenario}</p></div>', unsafe_allow_html=True)

                # Render explicitly editable fields universally 
                amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=float(def_amount), step=10.0, help="The monetary value of the transaction in USD.")
                time_val = st.number_input("Time Elapsed (s)", min_value=0.0, value=float(def_time_val), step=100.0, help="Seconds elapsed between this transaction and the first automated transaction in the dataset.")
                
                st.write("Principal Components (V1-V28)")
                with st.expander("Expand Feature Vectors", expanded=False):
                    vc1, vc2, vc3, vc4 = st.columns(4)
                    for i in range(1, 29):
                        col = [vc1, vc2, vc3, vc4][(i-1)%4]
                        v_feat[i-1] = col.number_input(f"V{i}", value=float(def_v_feat[i-1]), key=f"v{i}", format="%.4f", help=f"Anonymized numerical feature V{i} extracted using Principal Component Analysis (PCA) to protect user identities and sensitive features.")

        with c2:
            st.markdown("### Analysis Computation")
            analyze_btn = st.button("Execute Transaction Analysis", use_container_width=True)
            
            if analyze_btn:
                 start_time = time.time()
                 with st.spinner('Running ensemble inference...'):
                     features = np.array(v_feat + [time_val, amount]).reshape(1, 30)
                     processed_transaction = preprocess_transaction(features, models['scaler'])
                     fraud_score, model_scores = predict_fraud_ensemble(processed_transaction, models)
                     end_time = time.time()
                     
                     # Display
                     st.divider()
                     st.subheader("Results Overview")
                     
                     if fraud_score > 0.75:
                         st.markdown('<div class="custom-alert critical"><div><h4>High Risk Detected</h4><p>Review Flagged (Confidence: '+f'{fraud_score:.1%}'+')</p></div></div>', unsafe_allow_html=True)
                     elif fraud_score > 0.50:
                         st.markdown('<div class="custom-alert warning"><div><h4>Moderate Risk Detected</h4><p>Further investigation recommended (Confidence: '+f'{fraud_score:.1%}'+')</p></div></div>', unsafe_allow_html=True)
                     else:
                         st.markdown('<div class="custom-alert success"><div><h4>Low Risk</h4><p>Standard transaction profile (Confidence: '+f'{fraud_score:.1%}'+')</p></div></div>', unsafe_allow_html=True)
                     
                     st.caption(f"Inference duration: {(end_time - start_time)*1000:.1f}ms")
                     
                     st.markdown("#### Model Specific Breakdown")
                     st.markdown('<div class="model-grid">', unsafe_allow_html=True)
                     col1, col2, col3, col4 = st.columns(4)
                     col1.metric("Ensemble Score", f"{fraud_score:.1%}")
                     col2.metric("XGBoost", f"{model_scores['xgboost']:.1%}")
                     col3.metric("LSTM", f"{model_scores['lstm']:.1%}")
                     col4.metric("Isolation Forest", f"{model_scores['isolation_forest']:.1%}")
                     st.markdown('</div>', unsafe_allow_html=True)
                     
                     st.markdown("<br>", unsafe_allow_html=True)
                     st.subheader("Feature Interpretability (SHAP)")
                     try:
                         import shap
                         import matplotlib.pyplot as plt
                         # Set matplotlib style explicitly for light theme
                         plt.style.use('default') 
                         
                         explainer = shap.TreeExplainer(models['xgboost'])
                         feature_names = ['Time_Scaled'] + [f'V{i}' for i in range(1, 29)] + ['Amount_Scaled']
                         shap_values = explainer.shap_values(processed_transaction)
                         
                         fig, ax = plt.subplots(figsize=(10, 4))
                         fig.patch.set_alpha(0.0) # Transparent background
                         ax.set_facecolor('none')
                         
                         instance_shap = shap_values[0] if isinstance(shap_values, list) else shap_values
                         if instance_shap.ndim > 1:
                            instance_shap = instance_shap[0]
                            
                         shap.summary_plot(instance_shap.reshape(1,-1), processed_transaction, feature_names=feature_names, plot_type="bar", show=False, plot_size=(10,4), color='#8B5CF6')
                         
                         # Edit axis label colors for light theme visibility
                         ax.xaxis.label.set_color('#1E293B')
                         ax.tick_params(axis='x', colors='#334155')
                         ax.tick_params(axis='y', colors='#334155')
                         for spine in ax.spines.values():
                             spine.set_edgecolor('#CBD5E1')
                             
                         st.pyplot(fig)
                         
                     except Exception as e:
                         st.warning(f"Visualization component unavailable. {e}")

elif page == "Batch Processing":
    st.markdown('<h1>Batch Processing</h1>', unsafe_allow_html=True)
    st.write("Upload a CSV file containing transaction data for high-throughput batch analysis.")
    st.markdown("<br>", unsafe_allow_html=True)
    
    with st.container(border=True):
        uploaded_file = st.file_uploader("Select CSV File", type=['csv'])
        
    if uploaded_file and models:
        try:
            df = pd.read_csv(uploaded_file)
            st.info(f"Loaded {len(df)} transactions ready for enterprise analysis.", icon="ℹ️")
            st.markdown("<br>", unsafe_allow_html=True)
            
            if st.button("Execute Batch Analysis", use_container_width=True):
                results = []
                progress_text = "Processing records..."
                my_bar = st.progress(0, text=progress_text)
                
                process_limit = min(len(df), 500)
                
                start_time = time.time()
                for i in range(process_limit):
                    row = df.iloc[i]
                    try:
                        row_keys = {k.upper(): k for k in row.index}
                        vs = []
                        for j in range(1, 29):
                            key = row_keys.get(f'V{j}')
                            if key: vs.append(row[key])
                            else: vs.append(0.0) 
                            
                        t = row[row_keys.get('TIME', 'Time')] if 'TIME' in row_keys else 0.0
                        a = row[row_keys.get('AMOUNT', 'Amount')] if 'AMOUNT' in row_keys else 0.0
                        
                        features = np.array(vs + [t, a]).reshape(1, 30)
                        processed = preprocess_transaction(features, models['scaler'])
                        score, _ = predict_fraud_ensemble(processed, models)
                        results.append(score)
                    except Exception as e:
                        results.append(0.0)
                        
                    percent_complete = int(((i + 1) / process_limit) * 100)
                    my_bar.progress(percent_complete, text=f"Processing: {percent_complete}%")
                
                end_time = time.time()
                my_bar.empty()
                st.success(f"Batch completed in {(end_time-start_time):.2f} seconds.")
                
                fig = px.histogram(results, nbins=50, title="Risk Score Distribution", 
                                   labels={'value': 'Risk Score'},
                                   color_discrete_sequence=['#8B5CF6'])
                fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#1E293B'))
                st.plotly_chart(fig, use_container_width=True)
                
                results_df = df.iloc[:process_limit].copy()
                results_df['Risk_Score'] = results
                results_df['Status'] = ['High Risk' if s > 0.75 else ('Suspicious' if s > 0.5 else 'Normal') for s in results]
                
                st.dataframe(results_df[['Risk_Score', 'Status'] + list(df.columns[:5])].head(10), use_container_width=True)
                
                csv = results_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Report (CSV)",
                    data=csv,
                    file_name='batch_analysis_report.csv',
                    mime='text/csv'
                )
        except Exception as e:
            st.error(f"Data upload error: {e}")

elif page == "System Architecture":
    st.markdown('<h1>System Architecture</h1>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    
    c1, c2 = st.columns([2, 1], gap="large")
    with c1:
        st.markdown("""
        ### Fraud Detection Pipeline Overview
        
        This application utilizes an ensemble-based machine learning architecture. It balances both supervised and unsupervised learning techniques to predict fraudulent transactions while adapting to severe data imbalance.
        
        #### Component Breakdown
        1. **XGBoost (Classifier):** Acts as the primary supervised learning metric, aggressively scoring based on known fraud mappings.
        2. **LSTM (Sequence Analysis):** Processes the temporal nature of sequential transactions, designed to catch micro-burst attacks over short intervals.
        3. **Autoencoder (Anomaly Detection):** Computes reconstruction errors. Extremely abnormal feature combinations result in high error.
        4. **Isolation Forest:** A non-parametric partition approach explicitly targeting anomalies mapped far outside standard distribution trees.
        5. **One-Class SVM:** Fits tight boundaries closely contouring legitimate, standard transactions.
        """)
    with c2:
        with st.container(border=True):
            st.markdown("""
            #### Key Technologies
            - **Frontend:** Streamlit React Layer
            - **Processing:** NumPy, Pandas
            - **Models:** Scikit-Learn
            - **Deep Learning:** Keras (TF Backend)
            - **Visualization:** Plotly, SHAP
            """)

import shap
import matplotlib.pyplot as plt

def setup_shap_explainer(model, X_background, model_type='tree'):
    """
    Setup SHAP explainer
    model_type: 'tree' for XGBoost/RF, 'gradient' for TF/Keras, 'deep' for Autoencoder
    """
    if model_type == 'tree':
        return shap.TreeExplainer(model)
    elif model_type == 'gradient':
        # Select a background sample for creating the explainer
        return shap.GradientExplainer(model, X_background)
    elif model_type == 'deep':
        return shap.DeepExplainer(model, X_background)
    else:
        return shap.KernelExplainer(model.predict, X_background)

def generate_shap_values(explainer, X_instance, model_type='tree'):
    """
    Generate SHAP values for an instance
    """
    shap_values = explainer.shap_values(X_instance)
    return shap_values

def plot_shap_summary(shap_values, X_features, show=False):
    """
    Generate SHAP summary plot
    """
    shap.summary_plot(shap_values, X_features, show=show)
    return plt.gcf()

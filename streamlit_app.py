"""Climate Carbon Emissions LSTM Streamlit Interface"""
import streamlit as st
import numpy as np
import pandas as pd
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from main import ClimateEmissionsForecaster

st.set_page_config(page_title="Climate Carbon Emissions LSTM", layout="wide")
st.title("🌍 Climate Carbon Emissions Forecasting System")
st.markdown("**Novel Approach:** Spatiotemporal LSTM with Attention Mechanism for Regional CO2 Prediction")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Model Configuration")
    sequence_length = st.slider("Historical Months", min_value=12, max_value=48, value=24, step=6)
    forecast_horizon = st.slider("Forecast Months", min_value=6, max_value=24, value=12, step=6)
    n_regions = st.slider("Number of Regions", min_value=10, max_value=100, value=50, step=10)

with col2:
    st.subheader("Training Parameters")
    epochs = st.slider("Training Epochs", min_value=10, max_value=100, value=50, step=10)
    hidden_size = st.slider("LSTM Hidden Size", min_value=16, max_value=128, value=32, step=16)

if st.button("🚀 Train Model"):
    st.info("Training Spatiotemporal LSTM with Attention...")
    forecaster = ClimateEmissionsForecaster(sequence_length=sequence_length, forecast_horizon=forecast_horizon)
    
    df = forecaster.generate_synthetic_data(n_regions=n_regions, n_months=240)
    metrics = forecaster.train(df)
    forecaster.export_artifacts('thesis_outputs')
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("MAE (MMT CO2)", f"{metrics['mae']:.3f}")
    col2.metric("RMSE (MMT CO2)", f"{metrics['rmse']:.3f}")
    col3.metric("R² Score", f"{metrics['r2_score']:.4f}")
    col4.metric("Test Samples", f"{metrics['test_samples']}")

st.divider()

# Load and display artifacts
artifacts_dir = Path('thesis_outputs')
if artifacts_dir.exists():
    st.subheader("📊 Evaluation Results")
    
    with open(artifacts_dir / 'evaluation_metrics.json') as f:
        metrics_data = json.load(f)
    
    st.json(metrics_data)
    
    if (artifacts_dir / 'feature_importance.csv').exists():
        importance_df = pd.read_csv(artifacts_dir / 'feature_importance.csv')
        st.bar_chart(importance_df.set_index('feature')['importance_score'])
    
    if (artifacts_dir / 'model_architecture.json').exists():
        with open(artifacts_dir / 'model_architecture.json') as f:
            arch_data = json.load(f)
        st.subheader("🏗️ Model Architecture")
        st.json(arch_data)

st.divider()
st.markdown("**References & Novel Contributions:**\n"
            "- Attention mechanism captures multi-scale temporal dependencies\n"
            "- Spatiotemporal features engineer economic-climate interactions\n"
            "- Regional heterogeneity modeling with shared hidden states\n"
            "- Applicable to policy impact assessment and climate finance")

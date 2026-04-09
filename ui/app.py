import sys
import os
import collections

# 1. IMPORTANT: Patch for Experta & Python 3.10+ compatibility
if not hasattr(collections, 'Mapping'):
    import collections.abc
    collections.Mapping = collections.abc.Mapping

# 2. IMPORTANT: Fix Folder Paths to allow cross-folder imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
from ml_model.predict import make_prediction
from rule_based_system.expert_system import run_expert_system

# --- UI Configuration ---
st.set_page_config(page_title="Heart Disease AI System", page_icon="🫀", layout="wide")

st.markdown("<h1 style='text-align: center; color: #e63946;'>🫀 Heart Disease AI Diagnostic System</h1>", unsafe_allow_html=True)
st.markdown("<h5 style='text-align: center; color: #666;'>Comparing Symbolic AI (Rules) with Sub-symbolic AI (Machine Learning)</h5>", unsafe_allow_html=True)
st.divider()

# --- Tabs for Structure (مهم جداً للـ Dashboard) ---
tab1, tab2 = st.tabs(["🩺 Risk Prediction Engine", "📊 Data & Visualizations Dashboard"])

# ==========================================
# TAB 1: PREDICTION ENGINE
# ==========================================
with tab1:
    st.markdown("### 📋 Patient Information")
    st.info("Enter the patient's medical details below, then click **Run Full Analysis** to see how both AI systems diagnose the case.")

    with st.form("patient_form"):
        st.markdown("#### 👤 Demographics & Basic Vitals")
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", 1, 100, 62)
            trestbps = st.slider("Resting Blood Pressure (trestbps)", 80, 200, 160)
        with col2:
            sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female (0)" if x == 0 else "Male (1)")
            chol = st.slider("Cholesterol (chol)", 100, 600, 280)

        st.markdown("---")
        
        st.markdown("#### 🫀 ECG & Chest Pain Symptoms")
        col3, col4 = st.columns(2)
        with col3:
            cp = st.selectbox("Chest Pain Type (cp) [0-3]", [0, 1, 2, 3])
            restecg = st.selectbox("Resting ECG (restecg) [0-2]", [0, 1, 2])
        with col4:
            exang = st.selectbox("Exercise Induced Angina (exang)", options=[0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            thalach = st.slider("Max Heart Rate Achieved (thalach)", 60, 220, 110)

        st.markdown("---")
        
        st.markdown("#### 🔬 Advanced Clinical Metrics")
        col5, col6 = st.columns(2)
        with col5:
            fbs = st.selectbox("Fasting Blood Sugar > 120 (fbs)", options=[0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
            slope = st.selectbox("ST Slope (slope) [0-2]", [0, 1, 2])
            # تم التعديل لتكون thal بالقيمة الأصلية
            thal = st.selectbox("Thalassemia (thal)", options=[1, 2, 3], format_func=lambda x: f"{x} - " + ("Normal" if x==1 else "Fixed Defect" if x==2 else "Reversible Defect"))
        with col6:
            oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 6.0, 2.5)
            ca = st.slider("Major Vessels Blocked (ca)", 0, 4, 2)

        submitted = st.form_submit_button("📊 RUN FULL ANALYSIS", use_container_width=True)

    if submitted:
        patient_data = {
            "age": age, "sex": sex, "trestbps": trestbps, "chol": chol, 
            "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang, 
            "oldpeak": oldpeak, "slope": slope, "ca": ca, "cp": cp, "thal": thal
        }
        
        res_ml, prob_ml = make_prediction(patient_data)
        res_expert, reasons = run_expert_system(patient_data)
        
        st.divider()
        st.markdown("<h3 style='text-align: center;'>🔍 Analysis Results</h3>", unsafe_allow_html=True)
        st.write("") 
        
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            st.info("🤖 **Decision Tree (Machine Learning)**")
            ml_label = "High Risk (Heart Disease)" if res_ml == 0 else "Low Risk (Healthy)"
            ml_color = "red" if res_ml == 0 else "green"
            st.markdown(f"#### Result: **:{ml_color}[{ml_label}]**")
            
            prob_value = prob_ml[0] if res_ml == 0 else prob_ml[1]
            st.write(f"Confidence Score: **{prob_value*100:.2f}%**")
            st.progress(float(prob_value))
            
        with res_col2:
            st.warning("📜 **Rule-Based System (Experta)**")
            status_color = "red" if "High" in res_expert else "orange" if "Moderate" in res_expert else "green"
            st.markdown(f"#### Risk Level: **:{status_color}[{res_expert}]**")
            
            if reasons:
                with st.expander("🔍 View Medical Reasoning (Rules Triggered)", expanded=True):
                    for r in reasons:
                        st.write(f"- {r}")
            else:
                st.write("ℹ️ *No specific strong risk rules were triggered based on our knowledge base.*")

# ==========================================
# TAB 2: VISUALIZATION DASHBOARD
# ==========================================
with tab2:
    st.markdown("### 📊 Interactive Data Dashboard")
    st.write("Explore the actual dataset used to train our Machine Learning Model. Understanding the data is key to understanding the AI.")
    
    try:
        # 1. Setup paths to Raw Data and Saved Plots robustly
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_path = os.path.join(base_dir, 'data', 'raw_data.csv')
        
        # Paths to plots saved from notebooks/data_analysis.ipynb
        heatmap_plot_path = os.path.join(base_dir, 'notebooks', 'correlation_heatmap.png')
        distribution_plot_path = os.path.join(base_dir, 'notebooks', 'data_distribution_and_outliers.png')
        importance_plot_path = os.path.join(base_dir, 'notebooks', 'feature_importance.png')

        df_dash = pd.read_csv(data_path).dropna()
        
        # --- 1. TOP METRICS CARDS (Highly Professional Look) ---
        st.markdown("#### 📌 Dataset Overview")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(label="Total Patients", value=len(df_dash))
        m2.metric(label="High Risk (Sick)", value=len(df_dash[df_dash['target'] == 1]), delta="- Needs Attention", delta_color="inverse")
        m3.metric(label="Low Risk (Healthy)", value=len(df_dash[df_dash['target'] == 0]), delta="+ Good Health")
        m4.metric(label="Average Age", value=f"{int(df_dash['age'].mean())} yrs")
        
        st.divider()
        
        # --- 2. INTERACTIVE DATA EXPLORER (Dynamically filtered by Age) ---
        st.markdown("#### 🔎 Interactive Data Explorer")
        st.write("Use the slider to dynamically filter patient records by age and explore the true dataset values.")
        
        min_age, max_age = int(df_dash['age'].min()), int(df_dash['age'].max())
        age_filter = st.slider("Select Age Range:", min_value=min_age, max_value=max_age, value=(min_age, max_age))
        
        filtered_df = df_dash[(df_dash['age'] >= age_filter[0]) & (df_dash['age'] <= age_filter[1])]
        st.dataframe(filtered_df, use_container_width=True, height=200)
        
        st.divider()
        
        # --- 3. ADVANCED VISUALIZATIONS (Imported from notebooks/data_analysis.ipynb) ---
        st.markdown("#### 📈 Deep Data Analytics & Correlations")
        st.write("These high-resolution plots analyze correlations, data distributions, and feature significance based on our training data.")
        
        st.write("") # Spacer

        # Row 1: Feature Importance (Full Width - Very Informative)
        if os.path.exists(importance_plot_path):
            st.markdown("**Feature Significance Ranking (Based on Absolute Correlation)**")
            st.image(importance_plot_path, use_container_width=True, caption="Shows which clinical features have the highest impact on heart disease target.")
        else:
            st.warning(f"❌ Feature Importance Plot not found. Please run notebooks/data_analysis.ipynb.")
            
        st.write("") # Spacer

        # Row 2: Heatmap & Distributions (Side-by-Side)
        plot_col1, plot_col2 = st.columns(2)
        
        with plot_col1:
            if os.path.exists(heatmap_plot_path):
                st.markdown("**Correlation Heatmap**")
                st.image(heatmap_plot_path, use_container_width=True, caption="Heatmap showing linear correlations between numerical features.")
            else:
                st.error(f"❌ Correlation Heatmap not found.")
                
        with plot_col2:
            if os.path.exists(distribution_plot_path):
                st.markdown("**Data Distribution & Outliers**")
                st.image(distribution_plot_path, use_container_width=True, caption="Histograms and Boxplots for continuous clinical features.")
            else:
                st.error(f"❌ Data Distribution Plot not found.")
            
    except FileNotFoundError:
        st.error("❌ Raw dataset not found. Please ensure raw_data.csv exists in the data folder.")
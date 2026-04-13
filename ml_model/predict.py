import joblib
import pandas as pd
import os

def make_prediction(input_data):
    # 1. Setup paths robustly
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'ml_model', 'heart_model.pkl')
    columns_path = os.path.join(base_dir, 'ml_model', 'model_columns.pkl')
    scaler_path = os.path.join(base_dir, 'ml_model', 'scaler.pkl')

    # 2. Load the trained model, columns, and scaler
    model = joblib.load(model_path)
    model_columns = joblib.load(columns_path)
    scaler = joblib.load(scaler_path)
    
    # 3. Create a DataFrame initialized with 0 for all expected features
    df_input = pd.DataFrame(0.0, index=[0], columns=model_columns)
    
    # 4. Scale numerical inputs (Crucial step for handling normal user inputs)
    num_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    input_num_df = pd.DataFrame([input_data])[num_cols]
    
    # Apply the exact same MinMax scaling used during dataset processing
    scaled_values = scaler.transform(input_num_df)[0]
    
    # Map scaled values to our input row
    for i, col in enumerate(num_cols):
        if col in model_columns:
            df_input.at[0, col] = scaled_values[i]

    # 5. Process Binary inputs dynamically
    binary_cols = ['sex', 'fbs', 'exang']
    for col in binary_cols:
        if col in model_columns and col in input_data:
            df_input.at[0, col] = float(input_data[col])

    # 6. Process Multi-category inputs (Dynamic One-Hot Encoding)
    categorical_cols = ['cp', 'restecg', 'slope', 'ca', 'thal']
    for cat in categorical_cols:
        if cat in input_data:
            val = input_data[cat]
            # Try both int and float representations because Pandas sometimes saves dummy names as floats (e.g., restecg_1.0)
            col_name_int = f"{cat}_{int(val)}"
            col_name_float = f"{cat}_{float(val)}"
            
            # Only set to 1 if the feature was kept during correlation filtering in Step 1
            if col_name_int in model_columns:
                df_input.at[0, col_name_int] = 1.0
            elif col_name_float in model_columns:
                df_input.at[0, col_name_float] = 1.0
            
    # 7. Predict using the formatted data
    prediction = model.predict(df_input)[0]
    probabilities = model.predict_proba(df_input)[0]
    
    return int(prediction), probabilities

# Test the prediction logic directly from terminal
if __name__ == "__main__":
    # Test with the EXACT same High Risk patient data used in the Expert System
    sample_patient = {
        'age': 62, 'sex': 1, 'cp': 0, 'trestbps': 160, 'chol': 280, 
        'fbs': 1, 'restecg': 1, 'thalach': 110, 'exang': 1, 
        'oldpeak': 2.5, 'slope': 2, 'ca': 2, 'thal': 3
    }
    
    print("⏳ Processing raw patient data (scaling & encoding) and running ML Model...")
    pred, probs = make_prediction(sample_patient)
    risk = "High Risk" if pred == 0 else "Low Risk"
    
    print("\n" + "="*50)
    print(f"🤖 ML MODEL PREDICTION: {risk.upper()}")
    print("="*50)
    print(f"Probability of being Healthy (Low Risk) : {probs[1]*100:.2f}%")
    print(f"Probability of Heart Disease (High Risk): {probs[0]*100:.2f}%")

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

def process_data():
    # Set up file paths based on the project structure
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_data_path     = os.path.join(base_dir, 'data', 'raw_data.csv')
    cleaned_data_path = os.path.join(base_dir, 'data', 'cleaned_data.csv')
    scaler_path       = os.path.join(base_dir, 'ml_model', 'scaler.pkl')

    # 1. Load Dataset
    try:
        df = pd.read_csv(raw_data_path)
        print("✅ Dataset loaded successfully.")
    except FileNotFoundError:
        print(f"❌ Error: {raw_data_path} not found.")
        return

    # 2. Handle Missing Values
    # Since missing values are only in 3 rows out of 1025, dropping them is safe and optimal.
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True) 
    print("✅ Missing values handled (dropped incomplete rows).")

    # Define columns
    # Note: Columns like sex, fbs, and exang are binary (0/1), so no scaling is needed.
    numerical_cols  = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    categorical_cols = ['cp', 'restecg', 'slope', 'ca', 'thal']

    # 3. Normalize Data using MinMaxScaler
    scaler = MinMaxScaler()
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    
    # Ensure the ml_model directory exists before saving the scaler to avoid errors
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)
    print(f"✅ Numerical features normalized. Scaler saved at: {scaler_path}")

    # 4. Encode Categorical Variables (One-Hot Encoding)
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Convert boolean columns to integers (1/0) for model compatibility
    bool_cols = df.select_dtypes(include='bool').columns
    df[bool_cols] = df[bool_cols].astype(int)
    print("✅ Categorical variables encoded.")

    # 5. Feature Selection (Correlation analysis)
    # Calculate the correlation matrix with the target column, using absolute values
    correlation_matrix = df.corr()
    target_corr = correlation_matrix['target'].abs().sort_values(ascending=False)
    
    print("\n📊 Feature Correlations with Target:")
    print(target_corr.head(10)) # Display the top 10 most influential features

    # Set a threshold to drop features with very low correlation (e.g., less than 0.05)
    threshold = 0.05
    selected_features = target_corr[target_corr > threshold].index.tolist()
    
    # Filter the dataset to keep only the selected important features
    df = df[selected_features]
    print(f"\n✅ Feature selection applied. Kept {len(selected_features)} features out of {len(target_corr)}.")

    # 6. Save Cleaned Data
    # Ensure the data directory exists before saving
    os.makedirs(os.path.dirname(cleaned_data_path), exist_ok=True)
    df.to_csv(cleaned_data_path, index=False)
    print(f"✅ Cleaned dataset saved at: {cleaned_data_path}")

if __name__ == "__main__":
    process_data()
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

def train_robust_model():
    # 1. Setup logical project paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'cleaned_data.csv')
    model_path = os.path.join(base_dir, 'ml_model', 'heart_model.pkl')
    columns_path = os.path.join(base_dir, 'ml_model', 'model_columns.pkl')

    # 2. Load the preprocessed dataset (Cleaned Data)
    try:
        df = pd.read_csv(data_path)
        print("✅ Cleaned dataset loaded successfully.")
    except FileNotFoundError:
        print(f"❌ Error: {data_path} not found. Please run data_processing.py first.")
        return

    # 3. Separate features (X) and target (y)
    X = df.drop('target', axis=1)
    y = df['target']
    
    # 4. Split Data: 80% Train, 20% Test (As requested)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    
    # 5. Hyperparameter Tuning using GridSearchCV
    print("⏳ Tuning hyperparameters (Tree Depth & Min Samples per Split)...")
    param_grid = {
        'max_depth': [3, 4, 5],                
        'min_samples_split': [10, 20, 30],  
        'min_samples_leaf': [10, 15, 20],
        'class_weight': ['balanced']
    }
    
    dt = DecisionTreeClassifier(random_state=42)
    grid_search = GridSearchCV(dt, param_grid, cv=5, scoring='accuracy')
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    print(f"⚙️ Best Hyperparameters found: {grid_search.best_params_}")
    
    # 6. Evaluate Model (Measure performance using accuracy, precision, recall, and F1-score)
    y_pred = best_model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("\n" + "="*45)
    print("📈 FINAL DECISION TREE PERFORMANCE")
    print("="*45)
    print(f"Accuracy  : {accuracy*100:.2f}%")
    print(f"Precision : {precision*100:.2f}%")
    print(f"Recall    : {recall*100:.2f}%")
    print(f"F1-Score  : {f1*100:.2f}%")
    print("-" * 45)
    print(classification_report(y_test, y_pred))
    print("="*45)

    # 7. Save Model and exact columns for predict.py and UI
    joblib.dump(best_model, model_path)
    joblib.dump(X.columns.tolist(), columns_path)
    print(f"🚀 Model saved at: {model_path}")
    print(f"🚀 Columns saved at: {columns_path}")

if __name__ == "__main__":
    train_robust_model()
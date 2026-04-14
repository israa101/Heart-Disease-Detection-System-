# 🫀 Heart Disease Detection & Analysis System

## 📌 Project Overview
This project is an advanced Artificial Intelligence system designed to predict the risk of Heart Disease based on patient clinical data. It uniquely combines and compares two distinct branches of AI:
1. **Symbolic AI:** A Rule-Based Expert System implemented using `Experta`.
2. **Sub-symbolic AI (Machine Learning):** A Decision Tree Classifier implemented using `Scikit-Learn`.

The project includes a fully interactive, responsive web application built with **Streamlit** to allow medical professionals or users to input patient data and instantly see the diagnosis from both systems side-by-side, along with an interactive data dashboard.

---

## 📊 1. Data Processing & Visualization (EDA)
The dataset underwent rigorous preprocessing (handling duplicates, missing values, MinMax scaling, and One-Hot Encoding). After correlation analysis, **21 out of 23 features were kept** for optimal training.

### Exploratory Data Analysis (EDA) Insights:
*The following visualizations were generated during the data analysis phase to understand feature distributions and correlations:*

**Feature Correlations & Target Relationships:**
![Correlation Heatmap](notebooks/correlation_heatmap.png)

**Data Distribution & Outlier Detection:**
![Data Distribution](notebooks/data_distribution_and_outliers.png)

**Feature Importance for Heart Disease:**
![Feature Importance](notebooks/feature_importance.png)

---

## 🤖 2. Machine Learning Model (Decision Tree)
We built a robust, non-overfitting Decision Tree model. Using `GridSearchCV`, the model dynamically found the best hyperparameters:
- `class_weight`: 'balanced'
- `max_depth`: 3
- `min_samples_split`: 20

### 📈 Final Performance Metrics:
On an unseen test set (20% of the dataset), the model achieved highly realistic and reliable medical metrics:
- **Accuracy:** 80.33%
- **Precision:** 83.78%
- **Recall:** 83.78%
- **F1-Score:** 83.78%

---

## ⚖️ 3. Expert System vs. ML (The Edge Case)
One of the core objectives of this project was to compare traditional rigid rules with data-driven machine learning. This was perfectly demonstrated in our test cases:

### 🔴 Test Case 1 (The Edge Case Conflict)
A 60-year-old male with Hypertension (BP: 160), High Cholesterol (280), ST Depression (2.5), and blocked vessels.
- **Expert System Diagnosis:** **HIGH RISK**
  *(Triggered Rules: Blocked major vessels, Reversible Thalassemia defect, Severe ST Depression, Hypertension, etc.)*
- **ML Model Diagnosis:** **LOW RISK** (74.82% Confidence)
  *(Why? The ML model learned from historical data that patients with this exact combination, specifically lacking typical chest pain `cp=0`, often did not result in a positive heart disease target, showing its ability to capture non-linear hidden patterns).*

### 🟢 Test Case 2 (The Healthy Baseline)
A 35-year-old female with optimal vitals (BP: 115, Chol: 180, Max HR: 165) and clear vessels.
- **Expert System Diagnosis:** **LOW RISK**
  *(Triggered Rules: Young age with optimal cholesterol, Clear vessels, Normal ECG, Strong heart response).*
- **ML Model Diagnosis:** **LOW RISK** (Agrees perfectly with the rules for standard healthy cases).

---

## 💻 4. Interactive UI (Streamlit App)
A user-friendly dashboard was developed to allow real-time clinical testing. 

### High Risk Patient Analysis:
![High Risk Inputs](ui/test1_1.png)
![High Risk Results](ui/test1_2.png)

### Low Risk Patient Analysis:
![Low Risk Inputs](ui/test2_1.png)
![Low Risk Results](ui/test2_2.png)

---

## 📂 Project Structure (Verified)
```text
Heart_Disease_Detection/
│── data/                   # Dataset Storage
│   ├── raw_data.csv        # Original Dataset
│   ├── cleaned_data.csv    # Processed Dataset (After Step 1)
│── notebooks/              # Analysis & Visualization
│   ├── data_analysis.ipynb 
│   ├── model_training.ipynb 
│   ├── correlation_heatmap.png
│   ├── data_distribution_and_outliers.png
│   ├── feature_importance.png
│── rule_based_system/      # Expert System Logic
│   ├── rules.py 
│   ├── expert_system.py 
│── ml_model/               # ML Models & Scalers
│   ├── train_model.py 
│   ├── predict.py 
│   ├── heart_model.pkl
│   ├── model_columns.pkl
│   ├── scaler.pkl
│── utils/                  # Helper Scripts
│   ├── data_processing.py 
│── reports/                # Project Reports
│   ├── accuracy_comparison.md 
│── ui/                     # Streamlit Interface & Screenshots
│   ├── app.py 
│   ├── test1_1.png         # High Risk Input Case
│   ├── test1_2.png         # High Risk Result Case
│   ├── test2_1.png         # Low Risk Input Case
│   ├── test2_2.png         # Low Risk Result Case
│── README.md               
│── requirements.txt
```

---

## 🚀 Installation & Execution

Follow the steps below to run the project locally:

### 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Run Data Processing *(Optional)*

Use this step if you want to generate a new scaler or clean the dataset again.

```bash
python utils/data_processing.py
```

### 3️⃣ Train the Model *(Optional)*

Run this if you want to retrain the machine learning model.

```bash
python ml_model/train_model.py
```

### 4️⃣ Launch the Web Application

Start the Streamlit interface.

```bash
streamlit run ui/app.py
```

---

## 👩‍💻 Developed By

**Eng: Israa Hamdy**  
*Data Science & Artificial Intelligence Student*

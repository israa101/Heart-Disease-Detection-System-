# 📊 Accuracy Comparison: Rule-Based Expert System vs. Decision Tree Model

## 1. Overview
This project successfully implemented two distinct Artificial Intelligence approaches to predict Heart Disease risk:
- **Symbolic AI:** A Rule-Based Expert System using `Experta`.
- **Sub-symbolic AI (Machine Learning):** A Decision Tree Classifier using `Scikit-Learn`.

## 2. Rule-Based Expert System (Experta)
- **Approach:** Uses strict, human-defined medical logic (IF-THEN rules) based on clinical indicators (e.g., Blood Pressure, Cholesterol, ST Depression).
- **Pros:** 100% Explainable. When a prediction is made, the system outputs the exact medical rule that triggered the decision.
- **Cons:** Rigid. It cannot discover new patterns outside the predefined knowledge base. It may fail to classify patients with borderline or rare combinations of symptoms.

## 3. Decision Tree Classifier (Scikit-Learn)
- **Approach:** Data-driven. The algorithm learned patterns from a dataset of historical patient records.
- **Performance:** - **Accuracy:** 80.33%
  - **Precision:** 83.78%
  - **Recall:** 83.78%
  - **F1-Score:** 83.78%
- **Pros:** Capable of finding hidden non-linear relationships between features (like the combination of `oldpeak`, `thal`, and `exang`) that a human doctor might miss.
- **Cons:** Slightly less interpretable than direct rules, though Decision Trees are still considered "white-box" models compared to Deep Learning.

## 4. Key Differences & Insights
During testing, an interesting edge case was observed:
- A patient with ST Depression and high cholesterol was flagged as **"High Risk"** by the Expert System (strict medical logic).
- However, the **Decision Tree** classified the exact same patient as **"Low Risk"** based on historical data distributions (likely due to the absence of exercise-induced angina and a normal chest pain type in the historical similar cases).

## 5. Conclusion
- The **Expert System** acts as a cautious, traditional doctor adhering to textbook rules.
- The **Decision Tree** acts as a data scientist, making predictions strictly based on statistical probability and historical outcomes.
- **Best Practice:** A hybrid system where the ML model's prediction is validated by the Expert System's rules would provide the safest and most robust diagnostic tool.
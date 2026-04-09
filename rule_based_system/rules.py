import collections
# Fix for Experta compatibility with Python 3.10+
if not hasattr(collections, 'Mapping'):
    import collections.abc
    collections.Mapping = collections.abc.Mapping

from experta import *

class PatientInfo(Fact):
    """Patient clinical data (Raw inputs directly from the user/UI)"""
    pass

class HeartDiseaseExpert(KnowledgeEngine):
    def __init__(self):
        super().__init__()
        self.risk_level = "Low Risk"
        self.fired_reasons = []

    # ==========================================
    # 🔴 HIGH RISK RULES (Salience = 3 : Highest Priority)
    # ==========================================

    # Rule 1: Typical Angina combined with Exercise-Induced Angina
    @Rule(PatientInfo(cp=0, exang=1), salience=3)
    def rule_severe_angina(self):
        self.risk_level = "High Risk"
        self.fired_reasons.append("High Risk: Typical Angina coupled with Exercise-Induced Angina.")

    # Rule 2: Multiple major vessels blocked (Highly critical)
    @Rule(PatientInfo(ca=P(lambda x: x >= 2)), salience=3)
    def rule_blocked_vessels(self):
        self.risk_level = "High Risk"
        self.fired_reasons.append("High Risk: Multiple major vessels (2 or more) are blocked.")

    # Rule 3: Reversible Defect in Thalassemia
    @Rule(PatientInfo(thal=3), salience=3)
    def rule_thalassemia_reversible(self):
        self.risk_level = "High Risk"
        self.fired_reasons.append("High Risk: Thalassemia indicates a reversible defect (Blood flow issue).")

    # Rule 4: Severe ST Depression with Downsloping (Medically very dangerous)
    @Rule(PatientInfo(oldpeak=P(lambda x: x >= 2.0), slope=2), salience=3)
    def rule_severe_st_depression(self):
        self.risk_level = "High Risk"
        self.fired_reasons.append("High Risk: Severe ST Depression (>= 2.0) with a downsloping peak.")

    # ==========================================
    # 🟠 MODERATE RISK RULES (Salience = 2)
    # ==========================================

    # Rule 5: Hypertension with High Cholesterol in older patients
    @Rule(PatientInfo(trestbps=P(lambda x: x > 150), chol=P(lambda x: x > 250), age=P(lambda x: x > 55)), salience=2)
    def rule_hypertension_cholesterol(self):
        if self.risk_level == "Low Risk":
            self.risk_level = "Moderate Risk"
        self.fired_reasons.append("Moderate Risk: High Blood Pressure (>150) and Elevated Cholesterol (>250) in older age.")

    # Rule 6: High Fasting Blood Sugar (Diabetes Indicator) with Abnormal ECG
    @Rule(PatientInfo(fbs=1, restecg=P(lambda x: x >= 1)), salience=2)
    def rule_diabetic_ecg(self):
        if self.risk_level == "Low Risk":
            self.risk_level = "Moderate Risk"
        self.fired_reasons.append("Moderate Risk: Elevated Fasting Blood Sugar with Abnormal Resting ECG.")

    # Rule 7: Dangerously low maximum heart rate during exercise
    @Rule(PatientInfo(thalach=P(lambda x: x < 120)), salience=2)
    def rule_low_max_hr(self):
        if self.risk_level == "Low Risk":
            self.risk_level = "Moderate Risk"
        self.fired_reasons.append("Moderate Risk: Unusually low maximum heart rate achieved (< 120 bpm).")

    # Rule 8: Hypertension Stage 1
    @Rule(PatientInfo(trestbps=P(lambda x: x >= 140)), salience=2)
    def rule_hypertension(self):
        if self.risk_level == "Low Risk":
            self.risk_level = "Moderate Risk"
        self.fired_reasons.append("Moderate Risk: Stage 1 Hypertension detected (BP >= 140).")

    # ==========================================
    # 🟢 LOW RISK RULES (Salience = 1)
    # ==========================================

    # Rule 9: Completely clear vessels and normal ECG
    @Rule(PatientInfo(ca=0, restecg=0), salience=1)
    def rule_clear_vessels_normal_ecg(self):
        if self.risk_level == "Low Risk":
            self.fired_reasons.append("Good Indicator: Clear major vessels (CA=0) and Normal ECG.")

    # Rule 10: Normal Blood Pressure and No ST Depression
    @Rule(PatientInfo(trestbps=P(lambda x: x < 120), oldpeak=P(lambda x: x < 0.5)), salience=1)
    def rule_normal_vitals(self):
        if self.risk_level == "Low Risk":
            self.fired_reasons.append("Good Indicator: Healthy blood pressure and normal ST segment.")

    # Rule 11: Young age with excellent cholesterol levels
    @Rule(PatientInfo(age=P(lambda x: x < 45), chol=P(lambda x: x < 200)), salience=1)
    def rule_young_healthy_chol(self):
        if self.risk_level == "Low Risk":
            self.fired_reasons.append("Good Indicator: Young age (<45) with optimal cholesterol levels (<200).")

    # Rule 12: High maximum heart rate and no exercise angina (Very healthy heart response)
    @Rule(PatientInfo(thalach=P(lambda x: x > 150), exang=0), salience=1)
    def rule_strong_heart_response(self):
        if self.risk_level == "Low Risk":
            self.fired_reasons.append("Good Indicator: Strong heart response to exercise (High Max HR, No Angina).")
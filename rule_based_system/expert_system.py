import sys
import os

# Ensure the parent directory is in the system path so 'rule_based_system' can be imported correctly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rule_based_system.rules import HeartDiseaseExpert, PatientInfo

def run_expert_system(patient_data):
    """
    Initializes the engine, loads the patient data, runs inference,
    and returns the risk level along with triggered reasons.
    """
    engine = HeartDiseaseExpert()
    engine.reset()
    
    # Send the raw data dictionary directly as facts
    engine.declare(PatientInfo(**patient_data))
    engine.run()
    
    # Return the evaluated risk and the reasons triggered
    return engine.risk_level, engine.fired_reasons


# User Input Support Mechanism (CLI Testing)
if __name__ == "__main__":
    print("\n" + "="*50)
    print("🫀 Heart Disease Expert System (Diagnostic Test)")
    print("="*50)
    print("Please enter patient symptoms (Enter '0' or '1' where applicable):")
    
    try:
        sample_patient = {
            'age': int(input("Age: ")),
            'sex': int(input("Sex (1=Male, 0=Female): ")),
            'cp': int(input("Chest Pain Type (0-3): ")),
            'trestbps': int(input("Resting Blood Pressure (e.g., 120): ")),
            'chol': int(input("Cholesterol Level (e.g., 200): ")),
            'fbs': int(input("Fasting Blood Sugar > 120 mg/dl (1=True, 0=False): ")),
            'restecg': int(input("Resting ECG Results (0-2): ")),
            'thalach': int(input("Maximum Heart Rate Achieved (e.g., 150): ")),
            'exang': int(input("Exercise Induced Angina (1=Yes, 0=No): ")),
            'oldpeak': float(input("ST Depression (oldpeak, e.g., 1.5): ")),
            'slope': int(input("Slope of peak exercise ST segment (0-2): ")),
            'ca': int(input("Number of major vessels colored by fluoroscopy (0-4): ")),
            'thal': int(input("Thalassemia (1=Normal, 2=Fixed Defect, 3=Reversible Defect): "))
        }

        print("\n⏳ Analyzing patient data using Knowledge Base...")
        risk_level, reasons = run_expert_system(sample_patient)

        print("\n" + "="*50)
        print(f"🩺 DIAGNOSIS: {risk_level.upper()}")
        print("="*50)
        print("📝 Triggered Medical Rules:")
        if reasons:
            for reason in reasons:
                print(f"  - {reason}")
        else:
            print("  - No specific strong risk factors detected based on current rules.")
            
    except ValueError:
        print("\n❌ Error: Invalid input. Please enter numbers only.")
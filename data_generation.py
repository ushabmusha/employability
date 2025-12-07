import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def generate_synthetic_data():
    np.random.seed(42)
    n_samples = 1000

    data = pd.DataFrame({
        'Patient_ID': range(1, n_samples + 1),
        'Age': np.random.randint(18, 85, size=n_samples),
        'Gender': np.random.choice(['Male', 'Female'], size=n_samples, p=[0.48, 0.52]),
        'Height_cm': np.random.normal(170, 10, size=n_samples),
        'Weight_kg': np.random.normal(75, 15, size=n_samples),
        'BMI': np.random.uniform(18, 35, size=n_samples),
        'Systolic_BP': np.random.normal(120, 20, size=n_samples),
        'Diastolic_BP': np.random.normal(80, 15, size=n_samples),
        'Heart_Rate': np.random.normal(70, 12, size=n_samples),
        'Temperature_F': np.random.normal(98.6, 1.5, size=n_samples),
        'Blood_Sugar': np.random.normal(100, 30, size=n_samples),
        'Cholesterol': np.random.normal(200, 40, size=n_samples),
        'Hemoglobin': np.random.normal(14, 2, size=n_samples),
        'Smoking': np.random.choice(['Yes', 'No'], size=n_samples, p=[0.25, 0.75]),
        'Alcohol_Consumption': np.random.choice(['Yes', 'No'], size=n_samples, p=[0.3, 0.7]),
        'Exercise_Hours_Week': np.random.poisson(3, size=n_samples),
        'Diabetes': np.random.choice(['Yes', 'No'], size=n_samples, p=[0.15, 0.85]),
        'Hypertension': np.random.choice(['Yes', 'No'], size=n_samples, p=[0.20, 0.80]),
        'Heart_Disease': np.random.choice(['Yes', 'No'], size=n_samples, p=[0.10, 0.90]),
        'Hospital_Visits_Year': np.random.poisson(2, size=n_samples),
        'Insurance_Type': np.random.choice(['Public', 'Private', 'Uninsured'],
                                         size=n_samples, p=[0.4, 0.5, 0.1]),
        'Risk_Score': np.random.uniform(0, 100, size=n_samples)
    })

    # Calculate BMI properly
    data['BMI'] = data['Weight_kg'] / ((data['Height_cm'] / 100) ** 2)

    return data

if __name__ == "__main__":
    print("Generating synthetic patient data...")
    clean_data = generate_synthetic_data()

    # Save clean data
    clean_data.to_csv('clean_patient_data.csv', index=False)
    print(f"Clean dataset generated: {clean_data.shape}")
    print(f"Saved to: clean_patient_data.csv")
    print(f"Features: {list(clean_data.columns)}")
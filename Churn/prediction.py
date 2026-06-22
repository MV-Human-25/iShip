import pickle
import pandas as pd

model = pickle.load(
    open("churn_model.pkl", "rb")
)

customer = pd.DataFrame({
    "gender": ["Female"],
    "SeniorCitizen": [0],
    "Partner": ["Yes"],
    "Dependents": ["No"],
    "tenure": [12],
    "PhoneService": ["Yes"],
    "MultipleLines": ["No"],
    "InternetService": ["Fiber optic"],
    "OnlineSecurity": ["No"],
    "OnlineBackup": ["Yes"],
    "DeviceProtection": ["No"],
    "TechSupport": ["No"],
    "StreamingTV": ["Yes"],
    "StreamingMovies": ["Yes"],
    "Contract": ["Month-to-month"],
    "PaperlessBilling": ["Yes"],
    "PaymentMethod": ["Electronic check"],
    "MonthlyCharges": [85.50],
    "TotalCharges": [1026.00]
})

prediction = model.predict(customer)

probability = model.predict_proba(customer)

churn_probability = probability[0][1] * 100

print("\nRESULT")

if prediction[0] == "Yes":
    print("Customer Will Churn")
else:
    print("Customer Will Not Churn")

print(f"Churn Probability: {churn_probability:.2f}%")
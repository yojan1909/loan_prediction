import streamlit as st 
import pandas as pd  
 
import joblib 
 
# Step 2: Load trained model and feature names 
model = joblib.load("loan_model.pkl") 
features = joblib.load("loan_features.pkl") 
 
# Step 3: Create app title 
st.title("Loan Approval Prediction using Decision Tree") 
 
st.write("Enter applicant details to predict loan approval status.") 
 
# Step 4: Take input from user 
gender = st.selectbox("Gender", ["Male", "Female"]) 
 
married = st.selectbox("Married", ["Yes", "No"]) 
 
dependents = st.selectbox("Dependents", ["0", "1", "2", "3"]) 
 
education = st.selectbox("Education", ["Graduate", "Not Graduate"]) 
 
self_employed = st.selectbox("Self Employed", ["No", "Yes"]) 
 
applicant_income = st.number_input( 
    "Applicant Income", 
    min_value=0, 
    value=5000 
) 
 
coapplicant_income = st.number_input( 
    "Coapplicant Income", 
    min_value=0, 
    value=0 
) 
 
 
 
loan_amount = st.number_input( 
    "Loan Amount", 
    min_value=0, 
    value=150 
) 
 
loan_amount_term = st.selectbox( 
    "Loan Amount Term", 
    [120, 180, 240, 300, 360, 480] 
) 
 
credit_history = st.selectbox( 
    "Credit History", 
    [1.0, 0.0] 
) 
 
property_area = st.selectbox( 
    "Property Area", 
    ["Rural", "Semiurban", "Urban"] 
) 
 
# Step 5: Convert user input into numeric values 
gender_value = 1 if gender == "Male" else 0 
married_value = 1 if married == "Yes" else 0 
education_value = 1 if education == "Graduate" else 0 
self_employed_value = 1 if self_employed == "Yes" else 0 
 
property_area_value = { 
    "Rural": 0, 
    "Semiurban": 1, 
    "Urban": 2 
}[property_area] 
# Step 6: Create input dataframe 
input_data = pd.DataFrame([{ 
"Gender": gender_value, 
"Married": married_value, 
"Dependents": int(dependents), 
"Education": education_value, 
"Self_Employed": self_employed_value, 
"ApplicantIncome": applicant_income, 
"CoapplicantIncome": coapplicant_income, 
"LoanAmount": loan_amount, 
"Loan_Amount_Term": loan_amount_term, 
"Credit_History": credit_history, 
"Property_Area": property_area_value 
}]) 
# Step 7: Arrange columns in the same order as training data 
input_data = input_data[features] 
# Step 8: Prediction button 
if st.button("Predict Loan Status"):
    prediction = model.predict(input_data)
    if prediction[0] == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Rejected")

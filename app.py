import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ── Load model and scaler ──────────────────────────────
model  = joblib.load('churn_model.pkl')
scaler = joblib.load('scaler.pkl')

# ── Page config ────────────────────────────────────────
st.set_page_config(page_title='Customer Churn Prediction', page_icon='📊')
st.title('📊 Customer Churn Prediction')
col1, col2 = st.columns(2)
with col1:
    gender           = st.selectbox('Gender', ['Male', 'Female'])
    SeniorCitizen    = st.selectbox('Senior Citizen', ['No', 'Yes'])
    Partner          = st.selectbox('Partner', ['Yes', 'No'])
    Dependents       = st.selectbox('Dependents', ['Yes', 'No'])
    tenure           = st.slider('Tenure (months)', 0, 72, 12)
    PhoneService     = st.selectbox('Phone Service', ['Yes', 'No'])
    MultipleLines    = st.selectbox('Multiple Lines', ['Yes', 'No'])
    InternetService  = st.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])
    OnlineSecurity   = st.selectbox('Online Security', ['Yes', 'No'])
    OnlineBackup     = st.selectbox('Online Backup', ['Yes', 'No'])

with col2:
    DeviceProtection = st.selectbox('Device Protection', ['Yes', 'No'])
    TechSupport      = st.selectbox('Tech Support', ['Yes', 'No'])
    StreamingTV      = st.selectbox('Streaming TV', ['Yes', 'No'])
    StreamingMovies  = st.selectbox('Streaming Movies', ['Yes', 'No'])
    Contract         = st.selectbox('Contract', ['Month-to-month', 'One year', 'Two year'])
    PaperlessBilling = st.selectbox('Paperless Billing', ['Yes', 'No'])
    PaymentMethod    = st.selectbox('Payment Method', ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])
    MonthlyCharges   = st.slider('Monthly Charges ($)', 0, 120, 65)
    TotalCharges     = st.slider('Total Charges ($)', 0, 9000, 1500)


def preprocess(data):
    data['gender']           = 1 if data['gender'] == 'Male' else 0
    data['SeniorCitizen']    = 1 if data['SeniorCitizen'] == 'Yes' else 0
    data['Partner']          = 1 if data['Partner'] == 'Yes' else 0
    data['Dependents']       = 1 if data['Dependents'] == 'Yes' else 0
    data['PhoneService']     = 1 if data['PhoneService'] == 'Yes' else 0
    data['MultipleLines']    = 1 if data['MultipleLines'] == 'Yes' else 0
    data['OnlineSecurity']   = 1 if data['OnlineSecurity'] == 'Yes' else 0
    data['OnlineBackup']     = 1 if data['OnlineBackup'] == 'Yes' else 0
    data['DeviceProtection'] = 1 if data['DeviceProtection'] == 'Yes' else 0
    data['TechSupport']      = 1 if data['TechSupport'] == 'Yes' else 0
    data['StreamingTV']      = 1 if data['StreamingTV'] == 'Yes' else 0
    data['StreamingMovies']  = 1 if data['StreamingMovies'] == 'Yes' else 0
    data['PaperlessBilling'] = 1 if data['PaperlessBilling'] == 'Yes' else 0

    data['InternetService_Fiber optic'] = 1 if data['InternetService'] == 'Fiber optic' else 0
    data['InternetService_No']          = 1 if data['InternetService'] == 'No' else 0

    data['Contract_One year'] = 1 if data['Contract'] == 'One year' else 0
    data['Contract_Two year'] = 1 if data['Contract'] == 'Two year' else 0
    data['PaymentMethod_Credit card (automatic)']  = 1 if data['PaymentMethod'] == 'Credit card (automatic)' else 0
    data['PaymentMethod_Electronic check']         = 1 if data['PaymentMethod'] == 'Electronic check' else 0
    data['PaymentMethod_Mailed check']             = 1 if data['PaymentMethod'] == 'Mailed check' else 0
  
    del data['InternetService']
    del data['Contract']
    del data['PaymentMethod']

    return data
if st.button('🔮 Predict Churn'):

    input_data = {
        'gender': gender, 'SeniorCitizen': SeniorCitizen,
        'Partner': Partner, 'Dependents': Dependents,
        'tenure': tenure, 'PhoneService': PhoneService,
        'MultipleLines': MultipleLines, 'InternetService': InternetService,
        'OnlineSecurity': OnlineSecurity, 'OnlineBackup': OnlineBackup,
        'DeviceProtection': DeviceProtection, 'TechSupport': TechSupport,
        'StreamingTV': StreamingTV, 'StreamingMovies': StreamingMovies,
        'Contract': Contract, 'PaperlessBilling': PaperlessBilling,
        'PaymentMethod': PaymentMethod, 'MonthlyCharges': MonthlyCharges,
        'TotalCharges': TotalCharges
    }

    input_data = preprocess(input_data)
    input_df   = pd.DataFrame([input_data])

    # Scale numerical columns
    input_df[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.transform(
        input_df[['tenure', 'MonthlyCharges', 'TotalCharges']])

    # Predict
    prediction   = model.predict(input_df)[0]
    probability  = model.predict_proba(input_df)[0][1]

    # ── Show result ────────────────────────────────────
    st.subheader('Prediction Result')

    if prediction == 1:
        st.error(f'⚠️ This customer is likely to CHURN!')
        st.error(f'Churn Probability: {probability*100:.1f}%')
    else:
        st.success(f'✅ This customer will likely STAY!')
        st.success(f'Churn Probability: {probability*100:.1f}%')
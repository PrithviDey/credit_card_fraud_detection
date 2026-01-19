
import streamlit as st
import pandas as pd
import numpy as np
import pickle

# 1. Load the saved model and scaler
model = pickle.load(open('credit_card_model.sav', 'rb'))
scaler = pickle.load(open('scaler.sav', 'rb'))

st.set_page_config(page_title="Fraud Guard", layout="centered")

st.title("🛡️ Credit Card Fraud Detection System")
st.write("Enter the transaction details below to check for fraudulent activity.")

# 2. Create input fields for the user
# For a real app, you would include all features. 
# Here we create a layout for the most important ones as an example.
st.subheader("Transaction Information")
time = st.number_input("Transaction Time (seconds since first transaction)", value=0.0)
amount = st.number_input("Transaction Amount ($)", value=0.0)

st.subheader("V-Features (PCA Components)")
col1, col2, col3 = st.columns(3)
v1 = col1.number_input("V1", value=0.0)
v2 = col2.number_input("V2", value=0.0)
v3 = col3.number_input("V3", value=0.0)
# ... (In a full app, you'd add V4 through V28)
# For this demo, we'll fill the rest with 0s to match the model's expected 30 inputs
other_v_features = [0.0] * 25 

if st.button("Analyze Transaction"):
    # 3. Organize input into the correct format
    input_data = np.array([time, v1, v2, v3] + other_v_features + [amount]).reshape(1, -1)
    
    # 4. Scale the Time and Amount (just like we did during training)
    # Note: This is a simplified version. In production, you'd use the 
    # specific indices for Time and Amount.
    input_data_scaled = input_data # Apply your scaling logic here
    
    # 5. Make Prediction
    prediction = model.predict(input_data_scaled)
    
    if prediction[0] == 0:
        st.success("✅ This transaction appears to be LEGITIMATE.")
    else:
        st.error("🚨 WARNING: This transaction is flagged as FRAUDULENT!")
    
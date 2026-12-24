import joblib
import pandas as pd
import streamlit as st

saved = joblib.load("model.pkl")

st.title("Machine Failure Prediction")

machine_type = st.selectbox("Type", ["L", "M", "H"])
air = st.number_input("Air temperature (K)", 295.0, 305.0, 300.0)
process = st.number_input("Process temperature (K)", 305.0, 314.0, 310.0)
speed = st.number_input("Rotational speed (rpm)", 1100, 2900, 1500)
torque = st.number_input("Torque (Nm)", 3.0, 80.0, 40.0)
wear = st.number_input("Tool wear (min)", 0, 260, 100)

if st.button("Predict"):
    row = {
        "Air temperature": air,
        "Process temperature": process,
        "Rotational speed": speed,
        "Torque": torque,
        "Tool wear": wear,
        f"Type_{machine_type}": 1,
    }
    X = pd.DataFrame([row]).reindex(columns=saved["columns"], fill_value=0)
    risk = saved["model"].predict_proba(X)[0, 1]

    st.metric("Failure risk score", f"{risk:.0%}")
    if risk >= saved["threshold"]:
        st.error("Warning: check this machine")
    else:
        st.success("No warning")
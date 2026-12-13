from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "Credit_Score_Static_App" / "saved_models"
NUMERIC = ["Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts", "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Delay_from_due_date", "Num_of_Delayed_Payment", "Changed_Credit_Limit", "Num_Credit_Inquiries", "Outstanding_Debt", "Credit_Utilization_Ratio", "Credit_History_Years", "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance"]

st.set_page_config(page_title="Credit Score", page_icon="💳")
st.title("Credit Score Classification")
st.write("Musteri bilgilerinden kredi skorunu tahmin et. Bu arac egitim projesidir.")
model_name = st.selectbox("Model", ["Lojistik Regresyon", "Decision Tree"])
file_name = "logistic_regression.joblib" if model_name == "Lojistik Regresyon" else "decision_tree.joblib"
@st.cache_resource
def load_model(path):
    return joblib.load(path)
model = load_model(str(MODEL_DIR / file_name))
features = list(model.feature_names_in_)
occupations = [x.removeprefix("Occupation_") for x in features if x.startswith("Occupation_")]
credit_mix = ["Bad", "Good", "Standard", "Unknown"]
min_payment = ["No", "Yes", "Unknown"]
payment_behavior = ["High_spent_Large_value_payments"] + [x.removeprefix("Payment_Behaviour_") for x in features if x.startswith("Payment_Behaviour_")]
with st.form("credit_form"):
    st.subheader("Sayisal bilgiler")
    vals = {}
    cols = st.columns(2)
    defaults = [30, 50000, 4000, 4, 5, 10, 3, 10, 5, 10, 5, 1000, 30, 15, 100, 100, 300]
    for i, (name, default) in enumerate(zip(NUMERIC, defaults)):
        with cols[i % 2]:
            vals[name] = st.number_input(name.replace("_", " "), value=float(default), min_value=0.0)
    st.subheader("Kategorik bilgiler")
    c1, c2 = st.columns(2)
    with c1:
        vals["Occupation"] = st.selectbox("Meslek", occupations, index=occupations.index("Engineer") if "Engineer" in occupations else 0)
        vals["Credit_Mix"] = st.selectbox("Credit Mix", credit_mix, index=2)
    with c2:
        vals["Payment_of_Min_Amount"] = st.selectbox("Asgari odeme", min_payment)
        vals["Payment_Behaviour"] = st.selectbox("Odeme davranisi", payment_behavior)
    submit = st.form_submit_button("Skoru tahmin et", type="primary")
if submit:
    row = {name: 0 for name in features}
    row.update({name: vals[name] for name in NUMERIC})
    for field in ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]:
        dummy = f"{field}_{vals[field]}"
        if dummy in row:
            row[dummy] = 1
    frame = pd.DataFrame([row], columns=features)
    pred = model.predict(frame)[0]
    st.success(f"Tahmin edilen kredi sinifi: {pred}")
    if hasattr(model, "predict_proba"):
        st.metric("Model guveni", f"{model.predict_proba(frame).max() * 100:.1f}%")
st.caption("Bu tahmin gercek kredi karari yerine gecmez.")


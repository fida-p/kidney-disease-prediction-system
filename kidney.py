import joblib as jb
import streamlit as st 
import numpy as np

st.set_page_config(
    page_title="Kidney Disease Prediction",
    page_icon="🩺",
    layout="wide"
)

model=jb.load("model.pk1")
scaler=jb.load("scaler.pk1")
label_encoder=jb.load("label_encoder.pk1")




st.markdown("""
<style>
.main{
    background-color:#F7F9FC;
}
h1{
    color:#0E5CAD;
}
.stButton>button{
    width:100%;
    background-color:#0E5CAD;
    color:white;
    font-size:18px;
    border-radius:10px;
}
.stButton>button:hover{
    background-color:#0A3D75;
    color:white;
}
</style>
""", unsafe_allow_html=True)


st.sidebar.title("🩺 Kidney Disease Prediction")

st.sidebar.markdown("### Model Details")

st.sidebar.success("Algorithm : KNN")

st.sidebar.success("Accuracy : 81%")

st.sidebar.success("Top Features : 10")

st.sidebar.info("""
This application predicts whether a patient is likely to have Chronic Kidney Disease based on laboratory values.
""")



st.title("🩺 Chronic Kidney Disease Prediction System")

st.write(
    "Enter the patient's medical details below and click **Predict**."
)

st.markdown("---")



col1, col2 = st.columns(2)

with col1:

    potassium = st.number_input(
        "Potassium level (mEq/L)",
        
        format="%.2f"
    )

    creatinine = st.number_input(
        "Serum creatinine (mg/dl)",
        
        format="%.2f"
    )

    pth = st.number_input(
        "Parathyroid hormone (PTH) level",
        
        format="%.2f"
    )

    urine = st.number_input(
        "Urine output (ml/day)",
        
        format="%.2f"
    )

    egfr = st.number_input(
        "Estimated Glomerular Filtration Rate (eGFR)",
        
        format="%.2f"
    )

with col2:

    urea = st.number_input(
        "Blood urea (mg/dl)",
        
        format="%.2f"
    )

    crp = st.number_input(
        "C-reactive protein (CRP) level",
        
        format="%.2f"
    )

    wbc = st.number_input(
        "White blood cell count (cells/cumm)",
        
        format="%.2f"
    )

    sodium = st.number_input(
        "Sodium level (mEq/L)",
        
        format="%.2f"
    )

    il6 = st.number_input(
        "Interleukin-6 (IL-6) level",
        
        format="%.2f"
    )

st.markdown("---")


if st.button("🔍 Predict Kidney Disease"):

    sample = np.array([[
        potassium,
        creatinine,
        pth,
        urine,
        egfr,
        urea,
        crp,
        wbc,
        sodium,
        il6
    ]])

    sample_scaled = scaler.transform(sample)
    prediction = model.predict(sample_scaled)

    st.subheader("Prediction Result")


    if prediction[0] == 0:
        st.error("🔴 High Risk of Kidney Disease")

    elif prediction[0] == 1:
        st.warning("🟡 Low Risk of Kidney Disease")

    elif prediction[0] == 2:
        st.warning("🟠 Moderate Risk of Kidney Disease")

    elif prediction[0] == 3:
        st.success("✅ No Kidney Disease")

    elif prediction[0] == 4:
        st.error("🚨 Severe Kidney Disease")



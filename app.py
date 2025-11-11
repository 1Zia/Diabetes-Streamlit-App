import streamlit as st
import numpy as np
import pickle

model, scaler = pickle.load(open("model.pkl", "rb"))

st.set_page_config(page_title="Diabetes Predictor", layout="centered")

st.markdown("""
    <style>
        body {
            background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
            font-family: 'Poppins', sans-serif;
            color: white;
        }
        .main {a
            background: transparent;
        }
        .glass-card {
            background: rgba(255,255,255,0.08);
            padding: 32px;
            border-radius: 20px;
            backdrop-filter: blur(12px);
            box-shadow: 0px 0px 25px rgba(255,255,255,0.12);
            border: 1px solid rgba(255, 255, 255, 0.2);
            width: 420px;
            margin: auto;
        }
        input, select, textarea {
            border-radius: 10px !important;
        }
        h1, h2, h3 {
            text-align: center;
            font-weight: 600;
            color: #ffffff;
        }
        .stButton>button {
            width: 100%;
            padding: 12px;
            border-radius: 10px;
            background: #6a5af9;
            color: white;
            border: none;
            transition: 0.3s;
            font-size: 16px;
        }
        .stButton>button:hover {
            background: #8878ff;
            transform: scale(1.02);
        }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1>🩺 Diabetes Risk Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;opacity:0.8;'>This tool predicts diabetes risk based on medical parameters.</p>", unsafe_allow_html=True)

# Form UI
with st.container():
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)

    preg = st.number_input("👶 Pregnancies", min_value=0)
    glucose = st.number_input("🍬 Glucose Level", min_value=0)
    bp = st.number_input("💗 Blood Pressure", min_value=0)
    skin = st.number_input("📏 Skin Thickness", min_value=0)
    insulin = st.number_input("💉 Insulin Level", min_value=0)
    bmi = st.number_input("⚖️ BMI", min_value=0.0)
    dpf = st.number_input("🧬 Diabetes Pedigree Function", min_value=0.0)
    age = st.number_input("🎂 Age", min_value=1)

    if st.button("🔍 Predict Result"):
        
        input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])

        scaled_data = scaler.transform(input_data)

        result = model.predict(scaled_data)[0]

        if result == 1:
            st.error("⚠️ Result: **High Risk of Diabetes**\nPlease consult a doctor.")
        else:
            st.success("✅ Result: **No Diabetes Detected**\nKeep maintaining healthy lifestyle.")

    st.markdown("</div>", unsafe_allow_html=True)

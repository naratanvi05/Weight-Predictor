import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Lifestyle Weight Change Predictor", page_icon="⚖️")

@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler1.pkl", "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_artifacts()
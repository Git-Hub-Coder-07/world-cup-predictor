import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load the saved model and encoders
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('encoders.pkl', 'rb') as f:
    data_assets = pickle.load(f)

# Sidebar and Title
st.set_page_config(page_title="World Cup Attendance Predictor", layout="centered")
st.title("🏆 FIFA World Cup Match Attendance Predictor")
st.markdown("Predict the number of spectators for a match based on historical data using **Linear Regression**.")

# User Inputs
st.subheader("Match Details")
col1, col2 = st.columns(2)

with col1:
    year = st.number_input("Year of the Match", min_value=1930, max_value=2026, value=2026, step=4)
    stage = st.selectbox("Tournament Stage", data_assets['stages_list'])

with col2:
    home_team = st.selectbox("Home Team", data_assets['teams_list'])
    away_team = st.selectbox("Away Team", data_assets['teams_list'])

# Prediction Logic
if st.button("Predict Attendance"):
    try:
        # Encode inputs
        stage_enc = data_assets['stage'].transform([stage])[0]
        # We use the home encoder for both teams as they share the same names list
        home_enc = data_assets['home'].transform([home_team])[0]
        away_enc = data_assets['home'].transform([away_team])[0]

        # Prepare input array
        input_data = np.array([[year, stage_enc, home_enc, away_enc]])
        
        # Predict
        prediction = model.predict(input_data)[0]
        
        # Display Result
        st.success(f"Estimated Attendance: **{int(prediction):,}** people")
        
        # Add some context
        st.info("Note: Prediction is based on historical patterns of team popularity and tournament growth.")
        
    except Exception as e:
        st.error(f"Error in prediction: {e}. Ensure both teams were available in historical data.")

# Footer
st.markdown("---")
st.caption("Developed using World Cup Matches Dataset | Linear Regression Model")
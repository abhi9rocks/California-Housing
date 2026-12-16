
# ==========================================
# CALIFORNIA HOUSING PRICE PREDICTION
# ==========================================

# Import required libraries
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# 1. LOAD THE TRAINED MODEL
# ==========================================

# Load the previously trained Random Forest model.
# We don't need to train it again whenever the app starts.
model = joblib.load("housing_model.pkl")


# ==========================================
# 2. CONFIGURE STREAMLIT PAGE
# ==========================================

st.set_page_config(
    page_title="Housing Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# Application heading
st.title("🏠 California Housing Price Predictor")

st.write(
    "Enter housing and geographical details below "
    "to estimate the median house value."
)

st.divider()


# ==========================================
# 3. COLLECT USER INPUTS
# ==========================================

st.subheader("Enter Housing Details")

# Create two columns for a cleaner interface
col1, col2 = st.columns(2)

with col1:

    # Median income in tens of thousands of dollars
    med_inc = st.number_input(
        "Median Income",
        min_value=0.0,
        max_value=20.0,
        value=5.0,
        step=0.1,
        help="Income is represented in tens of thousands of dollars."
    )

    # Median age of houses in the district
    house_age = st.number_input(
        "House Age",
        min_value=1.0,
        max_value=52.0,
        value=20.0,
        step=1.0
    )

    # Average number of rooms per household
    ave_rooms = st.number_input(
        "Average Rooms",
        min_value=0.5,
        max_value=150.0,
        value=5.0,
        step=0.1
    )

    # Average number of bedrooms per household
    ave_bedrms = st.number_input(
        "Average Bedrooms",
        min_value=0.1,
        max_value=40.0,
        value=1.0,
        step=0.1
    )


with col2:

    # Total population of the district
    population = st.number_input(
        "Population",
        min_value=1.0,
        max_value=40000.0,
        value=1000.0,
        step=100.0
    )

    # Average number of people per household
    ave_occup = st.number_input(
        "Average Occupancy",
        min_value=0.5,
        max_value=1500.0,
        value=3.0,
        step=0.1
    )

    # Geographical coordinates
    latitude = st.number_input(
        "Latitude",
        min_value=32.0,
        max_value=43.0,
        value=34.0,
        step=0.1
    )

    longitude = st.number_input(
        "Longitude",
        min_value=-125.0,
        max_value=-113.0,
        value=-118.0,
        step=0.1
    )


st.divider()


# ==========================================
# 4. PREPARE INPUT FOR THE MODEL
# ==========================================

# Scikit-learn expects features in the same order
# used during model training.

feature_names = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
]

# Create a DataFrame from the user inputs
input_data = pd.DataFrame(
    [[
        med_inc,
        house_age,
        ave_rooms,
        ave_bedrms,
        population,
        ave_occup,
        latitude,
        longitude
    ]],
    columns=feature_names
)


# ==========================================
# 5. MAKE PREDICTION
# ==========================================

# Execute prediction only when user clicks the button
if st.button("Predict House Price", type="primary"):

    # Pass input data to the trained model
    prediction = model.predict(input_data)

    # The target is measured in units of $100,000.
    # Convert it into actual US dollars.
    predicted_price = prediction[0] * 100000

    # Display prediction
    st.success("Prediction Generated Successfully!")

    st.subheader("Estimated Median House Value")

    st.metric(
        label="Predicted House Value",
        value=f"${predicted_price:,.2f}"
    )

    # Display the submitted input values
    with st.expander("View Input Details"):
        st.dataframe(input_data)

    st.caption(
        "Note: This is an educational prediction based on "
        "historical California Housing data from 1990. "
        "It is not a current property valuation."
    )

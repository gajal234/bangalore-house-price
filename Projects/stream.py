import streamlit as st
import pandas as pd
import pickle


st.set_page_config(
    page_title="Bengaluru House Price Prediction",
    page_icon="🏠",
    layout="wide"
)


model = pickle.load(open("D:/ML/Projects/pkl_file/xgb_model.pkl", "rb"))
scaler = pickle.load(open("D:/ML/Projects/pkl_file/scaler.pkl", "rb"))
encoder = pickle.load(open("D:/ML/Projects/pkl_file/encoder.pkl", "rb"))
final_features = pickle.load(open("D:/ML/Projects/pkl_file/features.pkl", "rb"))

unique_location = pickle.load(open("D:/ML/Projects/pkl_file/unique_location.pkl", "rb"))
unique_availability = pickle.load(open("D:/ML/Projects/pkl_file/unique_availability.pkl", "rb"))
unique_area_type = pickle.load(open("D:/ML/Projects/pkl_file/unique_area_type.pkl", "rb"))


st.markdown("""
    <style>
        .title {
            font-size: 42px;
            font-weight: 800;
            color: #4A90E2;
            text-align: center;
        }
        .sub {
            text-align: center;
            color: #6E7E91;
            font-size: 18px;
        }
        .card {
            padding: 25px;
            background-color: white;
            border-radius: 12px;
            box-shadow: 0 4px 10px rgba(0,0,0,0.08);
        }
    </style>
""", unsafe_allow_html=True)


st.markdown("<div class='title'>🏠 Bengaluru House Price Prediction</div>", unsafe_allow_html=True)
st.markdown("<div class='sub'>Enter the details below to estimate property price</div>", unsafe_allow_html=True)
st.write("")


left, right = st.columns(2)

with left:
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    total_sqft = st.number_input("Total Sqft", min_value=200.0, step=50.0)
    bath = st.number_input("Bathrooms", min_value=1.0, step=1.0)
    bhk = st.number_input("BHK", min_value=1.0, step=1.0)
    price_per_sqft = st.number_input("Price per Sqft", min_value=3000.0, step=100.0)

    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown("<div class='card'>", unsafe_allow_html=True)

    location = st.selectbox("Select Location", sorted(unique_location))
    availability = st.selectbox("Select Availability", sorted(unique_availability))
    area_type = st.selectbox("Select Area Type", sorted(unique_area_type))

    st.markdown("</div>", unsafe_allow_html=True)


st.write("")
center = st.container()
with center:
    predict_btn = st.button("🔍 Predict Price", use_container_width=True)

 
if predict_btn:

    try:
        
        input_df = pd.DataFrame({
            "total_sqft": [total_sqft],
            "bath": [bath],
            "bhk": [bhk],
            "price_per_sqft": [price_per_sqft],
            "location": [location],
            "availability": [availability],
            "area_type": [area_type]
        })
 
        input_df[["location", "availability", "area_type"]] = encoder.transform(
            input_df[["location", "availability", "area_type"]]
        )
 
        input_df = input_df[final_features]

         
        input_df = scaler.transform(input_df)
 
        prediction = model.predict(input_df)[0]

        st.success(f"🏡 **Estimated House Price: ₹ {prediction:.2f} Lakhs**")

    except Exception as e:
        st.error(f"Error: {e}")

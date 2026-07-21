#Q1. (Setup and Libraries)
import streamlit as st   
import pandas as pd      
import joblib

#Q2. (Loading Model and Preprocessing Objects)
model = joblib.load("Model/LR_model.pkl")
scaler = joblib.load("Model/scaler.pkl")
encoded_columns = joblib.load("Model/columns.pkl")

#Q3. (Page Configuration)
st.set_page_config(
    page_title="Ford Car Price Predictor",
    layout="centered"
)

#Q4. (Title and Description)
st.title("Ford Car Price Predictor")
st.write("Enter the car details below to predict its selling price.")

#Q5. (Numerical Input Fields)
year = st.number_input("Manufacturing Year",2000,2025,2018)
mileage = st.number_input("Mileage",0,300000,20000)
tax = st.number_input("Road Tax",0,500,150)
mpg = st.number_input("MPG",0.0,100.0,50.0)
engineSize = st.number_input("Engine Size",0.5,6.0,1.5)

#Q6. (Categorical Input using Dropdowns)
transmission = st.selectbox(
    "Transmission",
    ["Automatic","Manual","Semi-Auto"]
)
fuelType = st.selectbox(
    "Fuel Type",
    ["Petrol","Diesel","Hybrid","Electric"]
)

#Q7. (Text Input and Predict Button)
model_name = st.text_input("Car Model")
predict = st.button("Predict Price")

#Q8. (Creating Input DataFrame & Encoding)
if predict:
    df = pd.DataFrame({
        "model":[model_name],
        "year":[year],
        "transmission":[transmission],
        "mileage":[mileage],
        "fuelType":[fuelType],
        "tax":[tax],
        "mpg":[mpg],
        "engineSize":[engineSize]
    })
    df = pd.get_dummies(df)
    df = df.reindex(columns=encoded_columns,fill_value=0)

#Q9. Feature Scaling and Prediction)
    num_cols=["year","mileage","tax","mpg","engineSize"]
    df[num_cols]=scaler.transform(df[num_cols])
    prediction = model.predict(df)
    st.success(f"Predicted Price : £{prediction[0]:,.2f}")
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import pickle
import os

# Set page config
st.set_page_config(
    page_title="Arōgyā | Stroke Prediction App",
    page_icon="🧠",
    layout="centered"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box-negative {
        background-color: #ccffcc;
        padding: 20px;
        border: 1px solid green;
        border-radius: 10px;
        text-align: center;
        margin: 20px 0;
    }
    .result-box-positive {
        background-color: #ffcccc;
        padding: 20px;
        border: 1px solid red;
        border-radius: 10px;
        text-align: center;
        margin: 20px 0;
    }
    .subheader {
        font-size: 1.5rem;
        font-weight: bold;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# App header
st.markdown("<h1 class='main-header'> Arōgyā | Stroke Risk Prediction</h1>", unsafe_allow_html=True)
st.markdown("This app predicts the risk of stroke based on your health data using an Artificial Neural Network model trained on balanced data using SMOTE.")

# Define mappings
gender_dict = {'Male': 0, 'Female': 1, 'Other': 2}
smoking_status_dict = {'Unknown': 0, 'never smoked': 1, 'formerly smoked': 2, 'smokes': 3}

# File uploader for dataset
def load_dataset():
    uploaded_file = st.file_uploader("Upload your dataset (CSV)", type="csv")
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        return df
    return None

# Load or train model and scaler
@st.cache_resource
def load_model(dataset=None):

    if dataset is not None:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout
        from keras.optimizers import Adam

        df = dataset.copy()

        # Drop missing
        df = df.dropna()

        # Encode categorical
        df['gender'] = df['gender'].map({'Male':0,'Female':1,'Other':2})
        df['ever_married'] = df['ever_married'].map({'No':0,'Yes':1})
        df['Residence_type'] = df['Residence_type'].map({'Rural':0,'Urban':1})
        df['work_type'] = df['work_type'].map({
            'Private':0,
            'Self-employed':1,
            'Govt_job':2,
            'children':3,
            'Never_worked':4
        })
        df['smoking_status'] = df['smoking_status'].map({
            'Unknown':0,
            'never smoked':1,
            'formerly smoked':2,
            'smokes':3
        })

        # Features & target
        X = df.drop(['stroke','id'], axis=1)
        feature_columns = X.columns.tolist()

        with open("features.pkl","wb") as f:
            pickle.dump(feature_columns,f)
        y = df['stroke']

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # SMOTE
        smote = SMOTE(random_state=42)
        X_train, y_train = smote.fit_resample(X_train, y_train)

        # Scale
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Build model
        model = Sequential([
            Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer=Adam(0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        model.fit(
            X_train, y_train,
            validation_data=(X_test,y_test),
            epochs=20,
            batch_size=32,
            verbose=1
        )

        model.save("stroke_model.keras")

        with open("scaler.pkl","wb") as f:
            pickle.dump(scaler,f)

        return model, scaler

    # Nếu không train thì load
    if os.path.exists("stroke_model.keras") and os.path.exists("scaler.pkl"):
        model = tf.keras.models.load_model("stroke_model.keras")
        with open("scaler.pkl","rb") as f:
            scaler = pickle.load(f)
        return model, scaler
    else:
        st.warning("⚠️ Please upload dataset and train the model first.")
        return None, None              

# Main application
with st.sidebar:
    st.header("Model Training")

    dataset = load_dataset()

    if dataset is not None:
        st.dataframe(dataset.head())

        if st.button("Train Model"):
            model, scaler = load_model(dataset)

            st.session_state.model = model
            st.session_state.scaler = scaler

    # Load model from session
    model = st.session_state.get("model", None)
    scaler = st.session_state.get("scaler", None)

# Input form
st.markdown("<p class='subheader'>Enter Your Health Information</p>", unsafe_allow_html=True)
col1, col2 = st.columns(2)

with col1:
    name = st.text_input("Name", "")
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", min_value=0, max_value=120, value=45)
    hypertension = st.selectbox("Hypertension", ["No", "Yes"])
    ever_married = st.selectbox("Ever Married", ["No", "Yes"])
    
with col2:
    heart_disease = st.selectbox("Heart Disease", ["No", "Yes"])
    avg_glucose_level = st.number_input("Average Glucose Level (mg/dL)", min_value=50.0, max_value=300.0, value=90.0)
    bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=25.0)
    smoking_status = st.selectbox("Smoking Status", ["never smoked", "formerly smoked", "smokes"])
    Residence_type = st.selectbox("Residence Type", ["Rural", "Urban"])

    work_type = st.selectbox("Work Type", 
        ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
# Convert inputs to numeric
hypertension = 1 if hypertension == "Yes" else 0
heart_disease = 1 if heart_disease == "Yes" else 0
ever_married = 1 if ever_married == "Yes" else 0
Residence_type = 1 if Residence_type == "Urban" else 0
work_type_dict = {
    "Private": 0,
    "Self-employed": 1,
    "Govt_job": 2,
    "children": 3,
    "Never_worked": 4
}

work_type = work_type_dict[work_type]

# Prediction function
def predict_stroke(model, scaler):
    
    #Load feature order đã lưu lúc train
    with open("features.pkl","rb") as f:
        feature_columns = pickle.load(f)

    input_data = pd.DataFrame([{
        'gender': gender_dict[gender],
        'age': age,
        'hypertension': hypertension,
        'heart_disease': heart_disease,
        'ever_married': ever_married,
        'work_type': work_type,
        'Residence_type': Residence_type,
        'avg_glucose_level': avg_glucose_level,
        'bmi': bmi,
        'smoking_status': smoking_status_dict[smoking_status]
    }])
    
    input_data = input_data[feature_columns]
    input_data_scaled = scaler.transform(input_data)

    prediction = model.predict(input_data_scaled)
    prob = float(prediction[0][0])

    return int(prob>0.25), prob

# Prediction trigger
if st.button("Predict Stroke Risk"):

    model = st.session_state.get("model", None)
    scaler = st.session_state.get("scaler", None)

    if model is None:
        st.error("Model is not loaded!")
        st.stop()

    if name.strip() == "":
        st.warning("Please enter your name.")
    else:
        with st.spinner("Calculating stroke risk..."):
            result, probability = predict_stroke(model, scaler)

        st.subheader("Prediction Result")

        if result == 0:
            st.success(f"Low Stroke Risk")
        else:
            st.error(f"High Stroke Risk")

        st.write(f"Probability: {probability:.2%}")

        # Summary
        st.subheader("Input Data Summary")

        summary_data = {
            'Name': name,
            'Gender': gender,
            'Age': age,
            'Hypertension': 'Yes' if hypertension == 1 else 'No',
            'Heart Disease': 'Yes' if heart_disease == 1 else 'No',
            'Avg. Glucose Level': f"{avg_glucose_level} mg/dL",
            'BMI': bmi,
            'Smoking Status': smoking_status
        }

        st.table(pd.DataFrame([summary_data]))
# Model performance visualization (will show after model training)
if 'model' in locals():
    st.markdown("<p class='subheader'>Model Performance</p>", unsafe_allow_html=True)
    st.write("The model was trained with SMOTE to balance the classes, which helps improve prediction accuracy for the minority class (stroke cases).")

# About section
with st.expander("About the Model and SMOTE"):
    st.write("""
    This application uses an Artificial Neural Network (ANN) model to predict the risk of stroke based on various health parameters.
    
    ### What is SMOTE?
    SMOTE (Synthetic Minority Over-sampling Technique) is a statistical technique for addressing class imbalance in datasets. In stroke prediction, typically only a small percentage of patients have positive stroke outcomes, creating a significant class imbalance.
    
    SMOTE works by:
    1. Taking samples from the minority class (stroke cases)
    2. Creating synthetic examples along the line segments joining the minority class samples
    3. Adding these synthetic examples to the training dataset
    
    This approach helps the model learn patterns from both classes more effectively, improving its ability to predict stroke risk.
    
    The model was trained on a balanced dataset containing information about patients with and without strokes, and it learned to identify patterns associated with increased stroke risk.
    
    Please note that this is a predictive tool and should not replace professional medical advice. Always consult with healthcare providers for proper diagnosis and treatment.
    """)

# Footer
st.markdown("""
---
<p style='text-align: center;'>© 2025 Arōgyā  |  Created by Minosh Perera</p>
""", unsafe_allow_html=True)


import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re # For cleaning marks input

# Load the trained model and label encoder
try:
    model = pickle.load(open('naive_bayes_model.pkl', 'rb'))
    le = pickle.load(open('label_encoder.pkl', 'rb'))
except FileNotFoundError:
    st.error("Error: Model or Label Encoder files not found. Please ensure 'naive_bayes_model.pkl' and 'label_encoder.pkl' are in the same directory.")
    st.stop()

# --- Helper functions (reused from notebook) ---
def performance_category(gpa):
    if gpa >= 2.5:
        return 'Good'
    elif gpa >= 1.5:
        return 'Average'
    else:
        return 'Poor'

def parse_marks_string(marks_str):
    # Clean the input string to handle common variations (e.g., extra spaces, non-numeric chars)
    marks_str = re.sub(r'[^0-9.,]', '', marks_str) # Keep only numbers, commas, and dots
    marks = [float(m.strip()) for m in marks_str.split(',') if m.strip() != '']
    return marks

# Streamlit UI
st.set_page_config(page_title="Student Performance Predictor", layout="centered")

st.title("🎓 Student Performance Prediction")
st.markdown("Enter student details to predict their performance category (Poor, Average, Good).")

# Input fields
st.header("Student Information")
student_name = st.text_input("Student Name")
age = st.slider("Age", 18, 30, 20)
semester = st.slider("Semester", 1, 10, 4)
gpa = st.number_input("GPA", min_value=0.0, max_value=4.0, value=2.5, step=0.01)

st.header("Subject Marks (Enter 5 marks separated by commas)")
marks_input = st.text_input("Example: 75, 80, 65, 90, 70", value="75, 80, 65, 90, 70")


if st.button("Predict Performance"):
    if not student_name:
        st.warning("Please enter a student name.")
    elif not marks_input:
        st.warning("Please enter subject marks.")
    else:
        # Preprocess input data
        try:
            parsed_marks = parse_marks_string(marks_input)
            if len(parsed_marks) != 5:
                st.warning(f"Please enter exactly 5 marks. You entered {len(parsed_marks)}.")
                st.stop()

            # Create dummy DataFrame to get the mean for imputation (if needed, though here we have all 5 marks)
            # In a real scenario, you would have stored means from training data.
            # For this demo, we'll use a placeholder mean for subjects.
            # Let's create a DataFrame with the subject structure we expect
            # This is a simplified approach, in production, one would save the training data's subject means.
            # For demonstration, we'll assume a fixed set of subjects or derive them dynamically if needed.

            # Creating a dictionary for the input features
            input_data = {
                'Age': age,
                'Semester': semester,
                'GPA': gpa
            }
            for i, mark in enumerate(parsed_marks):
                input_data[f'Subject{i+1}'] = mark

            # Convert to DataFrame, ensuring column order matches training data
            # The column order matters for scikit-learn models
            feature_columns = ['Age', 'Semester', 'Subject1', 'Subject2', 'Subject3', 'Subject4', 'Subject5', 'GPA']
            input_df = pd.DataFrame([input_data], columns=feature_columns)

            # Make prediction
            prediction_encoded = model.predict(input_df)
            predicted_performance = le.inverse_transform(prediction_encoded)

            st.success(f"Predicted Performance for {student_name}: **{predicted_performance[0]}**")

            st.subheader("Details:")
            st.write(f"**Entered GPA**: {gpa}")
            st.write(f"**Entered Marks**: {marks_input}")
            st.write(f"**Raw Prediction (Encoded)**: {prediction_encoded[0]}")

        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
            st.exception(e)

st.markdown("---")
st.markdown("**Note**: This is a demonstration based on a Naïve Bayes classifier trained on synthetic student data.")

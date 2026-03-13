Explainable Mental Health Risk Prediction System

An end-to-end Machine Learning and Explainable AI (XAI) system that predicts whether an individual is likely to seek mental health treatment based on workplace, behavioral, and demographic factors.

The project uses ensemble machine learning models (Random Forest and XGBoost) combined with SHAP explainability to understand the key drivers behind mental health treatment decisions. The system is deployed through a FastAPI backend and can be accessed through an interactive API or web interface.

📌 Project Objective

Mental health challenges often go unnoticed in workplace environments. The goal of this project is to:

Predict the likelihood of mental health treatment seeking

Identify the most influential workplace and personal factors

Provide interpretable explanations for model predictions

Build a deployable ML API service

This helps demonstrate how machine learning can support mental health awareness and early intervention systems.

🏗 Project Architecture

1. **Data**
2. **Data Cleaning & Preprocessing**
3. **Feature Engineering**
4. **Model Training**  
   - Random Forest  
   - XGBoost
5. **Model Evaluation**
6. **Explainable AI (SHAP)**
7. **FastAPI Backend**
8. **Frontend Interface**
   
📊 Dataset:

The project uses a mental health workplace survey dataset, which includes information about:
Workplace support systems
Mental health awareness
Personal mental health history
Demographic information

Key Features Used:
Feature	Description
Age	Age of the respondent
Gender	Gender identity
family_history	Family history of mental illness
work_interfere	Whether mental health interferes with work
no_employees	Company size
benefits	Availability of mental health benefits
care_options	Awareness of mental health care options
leave	Ease of taking medical leave
supervisor	Comfort discussing mental health with supervisor
phys_health_interview	Willingness to discuss physical health in interviews

Target variable:
treatment
Indicates whether the individual has sought mental health treatment.

Technologies Used:
Programming -
Python

Machine Learning -
Scikit-learn

XGBoost

Explainable AI

SHAP (SHapley Additive Explanations)

Backend -

FastAPI
Data Analysis
 
Pandas

NumPy

Matplotlib

Seaborn


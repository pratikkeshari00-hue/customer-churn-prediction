# Customer Churn Prediction System

An end-to-end machine learning web application that predicts subscription-based customer churn using Python, Pandas, Scikit-learn, and Streamlit.

## Tech Stack
- **Language:** Python
- **Data & ML:** Pandas, NumPy, Scikit-learn (`ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `RandomForestClassifier`)
- **Deployment:** Streamlit

## How It Works
1. Preprocesses numerical features with `StandardScaler` and categorical features with `OneHotEncoder` inside a Scikit-learn `ColumnTransformer` pipeline.
2. Trains and evaluates a `RandomForestClassifier` on an 80/20 stratified train-test split.
3. Serves real-time churn probability predictions through an interactive Streamlit interface.

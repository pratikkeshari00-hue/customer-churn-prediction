import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🎬",
    layout="wide"
)

@st.cache_resource
def load_and_train_model():
    rng = np.random.default_rng(42)
    n = 5000

    subscription_type = rng.choice(["Basic", "Standard", "Premium"], size=n, p=[0.34, 0.33, 0.33])
    fee_map = {"Basic": 8.99, "Standard": 13.99, "Premium": 17.99}
    monthly_fee = np.array([fee_map[s] for s in subscription_type])

    age = rng.integers(18, 71, size=n)
    gender = rng.choice(["Male", "Female", "Other"], size=n, p=[0.48, 0.48, 0.04])
    region = rng.choice(["North America", "Europe", "Asia", "South America", "Africa", "Oceania"], size=n)
    device = rng.choice(["TV", "Mobile", "Laptop", "Desktop", "Tablet"], size=n)
    payment_method = rng.choice(["Credit Card", "Debit Card", "PayPal", "Gift Card", "Crypto"], size=n)
    favorite_genre = rng.choice(["Action", "Comedy", "Drama", "Sci-Fi", "Thriller", "Horror", "Romance"], size=n)
    number_of_profiles = rng.integers(1, 6, size=n)
    watch_hours = np.round(rng.uniform(0.5, 90.0, size=n), 2)
    last_login_days = rng.integers(0, 61, size=n)
    avg_watch_time_per_day = np.round(watch_hours / 30.0, 2)

    # Realistic churn logic based on engagement, inactivity, plan, and payment friction
    churn_score = (
        (last_login_days > 28).astype(int) * 3.0
        + (watch_hours < 15).astype(int) * 2.5
        + (subscription_type == "Basic").astype(int) * 1.2
        + np.isin(payment_method, ["Gift Card", "Crypto"]).astype(int) * 1.0
        + (number_of_profiles == 1).astype(int) * 0.6
        + rng.normal(0, 0.25, size=n)
    )
    churned = (churn_score > 3.8).astype(int)

    df = pd.DataFrame({
        "age": age,
        "gender": gender,
        "subscription_type": subscription_type,
        "watch_hours": watch_hours,
        "last_login_days": last_login_days,
        "region": region,
        "device": device,
        "monthly_fee": monthly_fee,
        "payment_method": payment_method,
        "number_of_profiles": number_of_profiles,
        "avg_watch_time_per_day": avg_watch_time_per_day,
        "favorite_genre": favorite_genre,
        "churned": churned
    })

    X = df.drop("churned", axis=1)
    y = df["churned"]

    num_cols = ["age", "watch_hours", "last_login_days", "monthly_fee", "number_of_profiles", "avg_watch_time_per_day"]
    cat_cols = ["gender", "subscription_type", "region", "device", "payment_method", "favorite_genre"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=150, random_state=42)),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
    }
    return model, metrics

model, metrics = load_and_train_model()

# --- UI ---
st.title("🎬 Customer Churn Prediction System")
st.markdown("Predict subscription-based customer churn using a **Random Forest** model with Scikit-learn's **ColumnTransformer** pipeline.")

m1, m2, m3 = st.columns(3)
m1.metric("Test Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
m2.metric("Precision", f"{metrics['precision'] * 100:.1f}%")
m3.metric("Recall", f"{metrics['recall'] * 100:.1f}%")

st.divider()
st.subheader("Enter Subscriber Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.slider("Age", 18, 70, 28)
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    region = st.selectbox("Region", ["Asia", "North America", "Europe", "South America", "Africa", "Oceania"])
    device = st.selectbox("Primary Device", ["Mobile", "TV", "Laptop", "Desktop", "Tablet"])

with col2:
    subscription_type = st.selectbox("Subscription Plan", ["Basic", "Standard", "Premium"])
    fee_lookup = {"Basic": 8.99, "Standard": 13.99, "Premium": 17.99}
    monthly_fee = fee_lookup[subscription_type]
    st.number_input("Monthly Fee ($)", value=monthly_fee, disabled=True)
    payment_method = st.selectbox("Payment Method", ["Credit Card", "Debit Card", "PayPal", "Gift Card", "Crypto"])
    favorite_genre = st.selectbox("Favorite Genre", ["Action", "Comedy", "Drama", "Sci-Fi", "Thriller", "Horror", "Romance"])

with col3:
    watch_hours = st.slider("Monthly Watch Hours", 0.5, 90.0, 22.0, step=0.5)
    last_login_days = st.slider("Days Since Last Login", 0, 60, 10)
    number_of_profiles = st.slider("Active Profiles", 1, 5, 2)
    avg_watch_time_per_day = round(watch_hours / 30.0, 2)
    st.number_input("Avg Watch Time / Day (hrs)", value=avg_watch_time_per_day, disabled=True)

if st.button("Predict Churn Risk", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "subscription_type": subscription_type,
        "watch_hours": watch_hours,
        "last_login_days": last_login_days,
        "region": region,
        "device": device,
        "monthly_fee": monthly_fee,
        "payment_method": payment_method,
        "number_of_profiles": number_of_profiles,
        "avg_watch_time_per_day": avg_watch_time_per_day,
        "favorite_genre": favorite_genre,
    }])

    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    st.divider()
    if prediction == 1:
        st.error(f"⚠️ **High Churn Risk** — Churn Probability: **{prob * 100:.1f}%**")
        st.caption("Suggested Action: Trigger a targeted retention offer or re-engagement notification.")
    else:
        st.success(f"✅ **Likely to Retain** — Churn Probability: **{prob * 100:.1f}%**")
        st.caption("Subscriber engagement and billing profile indicate low attrition risk.")

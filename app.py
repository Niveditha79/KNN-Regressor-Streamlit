










# =========================================================
# IMPORT LIBRARIES
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
from sklearn.preprocessing import StandardScaler

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="KNN Regression Dashboard",
    layout="wide"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #F4F9FF;
}

/* Remove Black DataFrame Theme */
[data-testid="stDataFrame"] {
    background-color: white;
}

/* Main Title */
.main-title {
    font-size: 45px;
    font-weight: bold;
    color: #0B3C91;
}

/* Subtitles */
.sub-title {
    font-size: 30px;
    color: #1D3557;
    font-weight: bold;
}

/* Cards */
.card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 2px 10px rgba(0,0,0,0.1);
    text-align: center;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
}

/* Buttons */
.stButton>button {
    background-color: #2563EB;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
    border: none;
}

.stButton>button:hover {
    background-color: #1D4ED8;
    color: white;
}

/* Metric Text */
.metric-text {
    font-size: 28px;
    font-weight: bold;
    color: #0F172A;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("KNN Parameters")

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.5,
    0.2
)

n_neighbors = st.sidebar.slider(
    "Number of Neighbors (K)",
    1,
    20,
    5
)

weights = st.sidebar.selectbox(
    "Weights",
    ["uniform", "distance"]
)

metric = st.sidebar.selectbox(
    "Distance Metric",
    ["euclidean", "manhattan", "minkowski"]
)

# =========================================================
# TITLE
# =========================================================

st.markdown(
    '<p class="main-title">'
    'KNN Regression on Diabetes Dataset'
    '</p>',
    unsafe_allow_html=True
)

st.write(
    "This application performs "
    "K-Nearest Neighbors Regression "
    "on the Diabetes Dataset."
)

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv("data/diabetes.csv")

# =========================================================
# DATASET PREVIEW
# =========================================================

st.markdown(
    '<p class="sub-title">Dataset Preview</p>',
    unsafe_allow_html=True
)

st.dataframe(
    df.head(),
    use_container_width=True
)

# =========================================================
# INFO CARDS
# =========================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="card">
        <h3>Total Rows</h3>
        <p class="metric-text">{df.shape[0]}</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="card">
        <h3>Total Columns</h3>
        <p class="metric-text">{df.shape[1]}</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="card">
        <h3>Missing Values</h3>
        <p class="metric-text">
        {df.isnull().sum().sum()}
        </p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="card">
        <h3>Features</h3>
        <p class="metric-text">
        {len(df.columns)-1}
        </p>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# DATA TYPES + MISSING VALUES
# =========================================================

col5, col6 = st.columns(2)

with col5:

    st.markdown(
        '<p class="sub-title">Data Types</p>',
        unsafe_allow_html=True
    )

    st.dataframe(
        pd.DataFrame(df.dtypes,
        columns=["Data Type"]),
        use_container_width=True
    )

with col6:

    st.markdown(
        '<p class="sub-title">Missing Values</p>',
        unsafe_allow_html=True
    )

    st.dataframe(
        pd.DataFrame(
            df.isnull().sum(),
            columns=["Missing Count"]
        ),
        use_container_width=True
    )

# =========================================================
# STATISTICAL SUMMARY
# =========================================================

st.markdown(
    '<p class="sub-title">'
    'Statistical Summary'
    '</p>',
    unsafe_allow_html=True
)

st.dataframe(
    df.describe(),
    use_container_width=True
)

# =========================================================
# CORRELATION HEATMAP
# =========================================================

st.markdown(
    '<p class="sub-title">'
    'Correlation Heatmap'
    '</p>',
    unsafe_allow_html=True
)

fig, ax = plt.subplots(figsize=(8,4))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="Blues",
    ax=ax
)

st.pyplot(fig)

# =========================================================
# FEATURES AND TARGET
# =========================================================

X = df.drop("Outcome", axis=1)

y = df["Outcome"]

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=42
)

# =========================================================
# FEATURE SCALING
# =========================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# =========================================================
# MODEL TRAINING
# =========================================================

model = KNeighborsRegressor(
    n_neighbors=n_neighbors,
    weights=weights,
    metric=metric
)

model.fit(X_train, y_train)

# =========================================================
# PREDICTIONS
# =========================================================

y_pred = model.predict(X_test)

# =========================================================
# MODEL EVALUATION
# =========================================================

mse = mean_squared_error(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

# =========================================================
# METRICS
# =========================================================

st.markdown(
    '<p class="sub-title">'
    'Model Evaluation'
    '</p>',
    unsafe_allow_html=True
)

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric("MAE", f"{mae:.4f}")

with m2:
    st.metric("MSE", f"{mse:.4f}")

with m3:
    st.metric("RMSE", f"{rmse:.4f}")

with m4:
    st.metric("R² Score", f"{r2:.4f}")

# =========================================================
# ACTUAL VS PREDICTED
# =========================================================

col7, col8 = st.columns(2)

with col7:

    st.markdown(
        '<p class="sub-title">'
        'Actual vs Predicted'
        '</p>',
        unsafe_allow_html=True
    )

    fig2, ax2 = plt.subplots(figsize=(5,3))

    ax2.scatter(y_test, y_pred)

    ax2.set_xlabel("Actual")

    ax2.set_ylabel("Predicted")

    st.pyplot(fig2)

with col8:

    st.markdown(
        '<p class="sub-title">'
        'Residual Plot'
        '</p>',
        unsafe_allow_html=True
    )

    residuals = y_test - y_pred

    fig3, ax3 = plt.subplots(figsize=(5,3))

    ax3.scatter(y_pred, residuals)

    ax3.axhline(y=0, color='red')

    ax3.set_xlabel("Predicted")

    ax3.set_ylabel("Residuals")

    st.pyplot(fig3)

# =========================================================
# USER INPUT SECTION
# =========================================================

st.markdown(
    '<p class="sub-title">'
    'Predict Diabetes Outcome'
    '</p>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

with c1:
    pregnancies = st.number_input(
        "Pregnancies",
        value=1.0
    )

    glucose = st.number_input(
        "Glucose",
        value=100.0
    )

with c2:
    bloodpressure = st.number_input(
        "Blood Pressure",
        value=70.0
    )

    skinthickness = st.number_input(
        "Skin Thickness",
        value=20.0
    )

with c3:
    insulin = st.number_input(
        "Insulin",
        value=80.0
    )

    bmi = st.number_input(
        "BMI",
        value=25.0
    )

with c4:
    diabetespedigreefunction = st.number_input(
        "Diabetes Pedigree Function",
        value=0.5
    )

    age = st.number_input(
        "Age",
        value=30.0
    )

# =========================================================
# PREDICTION BUTTON
# =========================================================

if st.button("Predict"):

    input_data = pd.DataFrame({

        "Pregnancies": [pregnancies],

        "Glucose": [glucose],

        "BloodPressure": [bloodpressure],

        "SkinThickness": [skinthickness],

        "Insulin": [insulin],

        "BMI": [bmi],

        "DiabetesPedigreeFunction": [
            diabetespedigreefunction
        ],

        "Age": [age]

    })

    # Scale Input Data
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)

    st.success(
        f"Predicted Diabetes Outcome: "
        f"{prediction[0]:.4f}"
    )
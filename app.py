import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Random Forest Regression",
    page_icon="🏠",
    layout="wide"
)

# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

h1, h2, h3 {
    color: #00F5FF;
}

.stButton>button {
    background-color: #00F5FF;
    color: black;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# TITLE
# =====================================

st.title("🏠 House Price Prediction using Random Forest")

st.markdown("---")

# =====================================
# LOAD DATASET
# =====================================

data = fetch_california_housing()

X = data.data
y = data.target

features = data.feature_names

df = pd.DataFrame(X, columns=features)

df['Price'] = y

# =====================================
# DATA PREVIEW
# =====================================

st.subheader("📊 Dataset Preview")

st.dataframe(df.head())

# =====================================
# DATASET SHAPE
# =====================================

st.subheader("📐 Dataset Shape")

st.write(df.shape)

# =====================================
# VISUALIZATION
# =====================================

st.subheader("📈 Data Visualization")

col1, col2 = st.columns(2)

# -------- BOXPLOT --------

with col1:

    selected_feature = st.selectbox(
        "Select Feature",
        features
    )

    fig1, ax1 = plt.subplots(figsize=(4,3))

    ax1.boxplot(df[selected_feature])

    ax1.set_title(f"{selected_feature} Boxplot")

    st.pyplot(fig1)

# -------- SCATTER PLOT --------

with col2:

    fig2, ax2 = plt.subplots(figsize=(4,3))

    ax2.scatter(
        df['MedInc'],
        df['Price'],
        alpha=0.5
    )

    ax2.set_xlabel("Median Income")

    ax2.set_ylabel("House Price")

    ax2.set_title("Income vs Price")

    st.pyplot(fig2)

# =====================================
# HEATMAP
# =====================================

st.subheader("🔥 Correlation Heatmap")

fig_heat, ax_heat = plt.subplots(figsize=(10,8))

sns.heatmap(
    df.corr(),
    cmap='coolwarm',
    linewidths=0.5,
    ax=ax_heat
)

ax_heat.set_title("Feature Correlation Heatmap")

st.pyplot(fig_heat)

# =====================================
# OUTLIER REMOVAL
# =====================================

cleaned_df = df.copy()

for col in cleaned_df.columns[:-1]:

    Q1 = cleaned_df[col].quantile(0.25)

    Q3 = cleaned_df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR

    upper_limit = Q3 + 1.5 * IQR

    cleaned_df = cleaned_df[
        (cleaned_df[col] >= lower_limit) &
        (cleaned_df[col] <= upper_limit)
    ]

# =====================================
# CLEANED DATASET SHAPE
# =====================================

st.subheader("🧹 Dataset Shape After Outlier Removal")

st.write(cleaned_df.shape)

# =====================================
# FEATURES & TARGET
# =====================================

X = cleaned_df.drop('Price', axis=1)

y = cleaned_df['Price']

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================
# RANDOM FOREST REGRESSOR
# =====================================

model = RandomForestRegressor()

# =====================================
# GRIDSEARCH PARAMETERS
# =====================================

params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5, 10]
}

# =====================================
# GRIDSEARCHCV
# =====================================

grid = GridSearchCV(
    estimator=model,
    param_grid=params,
    cv=5,
    scoring='r2',
    n_jobs=-1
)

grid.fit(X_train, y_train)

# =====================================
# BEST MODEL
# =====================================

best_model = grid.best_estimator_

# =====================================
# PREDICTIONS
# =====================================

y_pred = best_model.predict(X_test)

# =====================================
# METRICS
# =====================================

r2 = r2_score(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

# =====================================
# MODEL PERFORMANCE
# =====================================

st.subheader("📊 Model Performance")

m1, m2, m3 = st.columns(3)

with m1:

    st.metric(
        "R² Score",
        round(r2, 4)
    )

with m2:

    st.metric(
        "MSE",
        round(mse, 4)
    )

with m3:

    st.metric(
        "MAE",
        round(mae, 4)
    )

# =====================================
# BEST PARAMETERS
# =====================================

st.subheader("⚙️ Best Parameters")

st.write(grid.best_params_)

# =====================================
# ACTUAL VS PREDICTED
# =====================================

st.subheader("📉 Actual vs Predicted")

fig3, ax3 = plt.subplots(figsize=(5,4))

ax3.scatter(
    y_test,
    y_pred,
    alpha=0.6
)

ax3.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r'
)

ax3.set_xlabel("Actual Prices")

ax3.set_ylabel("Predicted Prices")

ax3.set_title("Random Forest Predictions")

st.pyplot(fig3)

# =====================================
# FEATURE IMPORTANCE
# =====================================

st.subheader("⭐ Feature Importance")

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

fig4, ax4 = plt.subplots(figsize=(8,6))

ax4.barh(
    importance['Feature'][:10],
    importance['Importance'][:10]
)

ax4.set_xlabel("Importance")

ax4.set_ylabel("Feature")

ax4.set_title("Top 10 Important Features")

ax4.invert_yaxis()

st.pyplot(fig4)

# =====================================
# USER INPUT SECTION
# =====================================

st.markdown("---")

st.subheader("🏡 Predict House Price")

c1, c2 = st.columns(2)

with c1:

    MedInc = st.slider(
        "Median Income",
        0.0,
        15.0,
        3.5
    )

    HouseAge = st.slider(
        "House Age",
        1.0,
        60.0,
        25.0
    )

    AveRooms = st.slider(
        "Average Rooms",
        1.0,
        15.0,
        5.0
    )

    AveBedrms = st.slider(
        "Average Bedrooms",
        1.0,
        5.0,
        1.0
    )

with c2:

    Population = st.slider(
        "Population",
        1.0,
        10000.0,
        1000.0
    )

    AveOccup = st.slider(
        "Average Occupancy",
        1.0,
        10.0,
        3.0
    )

    Latitude = st.slider(
        "Latitude",
        32.0,
        42.0,
        34.0
    )

    Longitude = st.slider(
        "Longitude",
        -125.0,
        -114.0,
        -118.0
    )

# =====================================
# INPUT DATAFRAME
# =====================================

input_df = pd.DataFrame([[
    MedInc,
    HouseAge,
    AveRooms,
    AveBedrms,
    Population,
    AveOccup,
    Latitude,
    Longitude
]], columns=X.columns)

# =====================================
# PREDICTION
# =====================================

prediction = best_model.predict(input_df)

# =====================================
# BUTTON
# =====================================

if st.button("Predict Price"):

    st.success(
        f"🏠 Predicted House Price: ${prediction[0] * 100000:.2f}"
    )

# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.info("with love made by ~Chaitanya ❤️")
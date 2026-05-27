import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Random Forest Classification",
    page_icon="🌲",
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

st.title("🌲 Breast Cancer Prediction using Random Forest")

st.markdown("---")

# =====================================
# LOAD DATASET
# =====================================

data = load_breast_cancer()

X = data.data
y = data.target

features = data.feature_names

df = pd.DataFrame(X, columns=features)

df['target'] = y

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

# -------- TARGET DISTRIBUTION --------

with col1:

    fig1, ax1 = plt.subplots(figsize=(4,3))

    df['target'].value_counts().plot(
        kind='bar',
        ax=ax1
    )

    ax1.set_title("Target Distribution")

    ax1.set_xlabel("Class")

    ax1.set_ylabel("Count")

    st.pyplot(fig1)

# -------- CORRELATION --------

with col2:

    correlation = df.corr()['target'].sort_values()

    fig2, ax2 = plt.subplots(figsize=(4,3))

    correlation.plot(
        kind='barh',
        ax=ax2
    )

    ax2.set_title("Feature Correlation")

    st.pyplot(fig2)

# =====================================
# HEATMAP
# =====================================

st.subheader("🔥 Correlation Heatmap")

fig_heat, ax_heat = plt.subplots(figsize=(8,6))

sns.heatmap(
    df.corr(),
    cmap='coolwarm',
    linewidths=0.3,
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

X = cleaned_df.drop('target', axis=1)

y = cleaned_df['target']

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
# RANDOM FOREST MODEL
# =====================================

best_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=2,
    random_state=42
)

best_model.fit(X_train, y_train)

# =====================================
# PREDICTIONS
# =====================================

y_pred = best_model.predict(X_test)

# =====================================
# ACCURACY
# =====================================

accuracy = accuracy_score(y_test, y_pred)

# =====================================
# MODEL PERFORMANCE
# =====================================

st.subheader("📊 Model Performance")

m1, m2 = st.columns(2)

with m1:

    st.metric(
        "Accuracy",
        round(accuracy, 4)
    )

with m2:

    st.metric(
        "Correct Predictions",
        f"{(y_pred == y_test).sum()}/{len(y_test)}"
    )

# =====================================
# MODEL PARAMETERS
# =====================================

st.subheader("⚙️ Model Parameters")

st.write({
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_split": 2
})

# =====================================
# CONFUSION MATRIX
# =====================================

st.subheader("📉 Confusion Matrix")

fig3, ax3 = plt.subplots(figsize=(4,3))

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    ax=ax3
)

ax3.set_title("Confusion Matrix")

ax3.set_xlabel("Predicted")

ax3.set_ylabel("Actual")

st.pyplot(fig3)

# =====================================
# CLASSIFICATION REPORT
# =====================================

st.subheader("🧠 Classification Report")

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(report_df)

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

st.subheader("🩺 Predict Cancer Type")

selected_features = [
    'mean radius',
    'mean texture',
    'mean perimeter',
    'mean area',
    'mean smoothness'
]

input_values = []

c1, c2 = st.columns(2)

for idx, feature in enumerate(selected_features):

    min_val = float(df[feature].min())

    max_val = float(df[feature].max())

    mean_val = float(df[feature].mean())

    with c1 if idx % 2 == 0 else c2:

        value = st.slider(
            feature,
            min_val,
            max_val,
            mean_val
        )

    input_values.append(value)

# =====================================
# TRAIN SMALL MODEL FOR USER INPUT
# =====================================

X_selected = cleaned_df[selected_features]

y_selected = cleaned_df['target']

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_selected,
    y_selected,
    test_size=0.2,
    random_state=42
)

model_selected = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=2,
    random_state=42
)

model_selected.fit(X_train_s, y_train_s)

# =====================================
# INPUT DATAFRAME
# =====================================

input_df = pd.DataFrame(
    [input_values],
    columns=selected_features
)

# =====================================
# PREDICTION
# =====================================

prediction = model_selected.predict(input_df)

result = (
    "Benign (Non-Cancerous)"
    if prediction[0] == 1
    else "Malignant (Cancerous)"
)

# =====================================
# BUTTON
# =====================================

if st.button("Predict"):

    if prediction[0] == 1:

        st.success(f"🟢 Prediction: {result}")

    else:

        st.error(f"🔴 Prediction: {result}")

# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.info("with love made by ~Chaitanya ❤️")
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

from sklearn.datasets import load_breast_cancer

# ==================================
# PAGE CONFIG
# ==================================

st.set_page_config(
    page_title="PCA Dashboard",
    page_icon="🧠",
    layout="wide"
)

# ==================================
# LOAD FILES
# ==================================

scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")
model = joblib.load("rf_model.pkl")

data = load_breast_cancer()

df = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

df["target"] = data.target

# ==================================
# TITLE
# ==================================

st.title("🧠 PCA + Random Forest Dashboard")

st.markdown(
"""
Explore PCA dimensionality reduction and breast cancer classification.
"""
)

# ==================================
# SIDEBAR
# ==================================

st.sidebar.header("⚙ Controls")

feature_x = st.sidebar.selectbox(
    "X Axis",
    df.columns[:-1],
    index=0
)

feature_y = st.sidebar.selectbox(
    "Y Axis",
    df.columns[:-1],
    index=1
)

show_data = st.sidebar.checkbox(
    "Show Dataset",
    True
)

# ==================================
# METRICS
# ==================================

c1,c2,c3,c4 = st.columns(4)

c1.metric(
    "Records",
    len(df)
)

c2.metric(
    "Features",
    30
)

c3.metric(
    "Classes",
    2
)

c4.metric(
    "PCA Components",
    10
)

# ==================================
# DATASET
# ==================================

if show_data:

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

# ==================================
# CLASS DISTRIBUTION
# ==================================

st.subheader("Class Distribution")

fig1 = px.pie(
    df,
    names="target",
    title="Benign vs Malignant"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

# ==================================
# FEATURE EXPLORER
# ==================================

st.subheader("Feature Explorer")

fig2 = px.scatter(
    df,
    x=feature_x,
    y=feature_y,
    color=df["target"].astype(str)
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# ==================================
# PCA
# ==================================

X_scaled = scaler.transform(
    df.drop("target", axis=1)
)

X_pca = pca.transform(X_scaled)

pca_df = pd.DataFrame(
    X_pca,
    columns=[f"PC{i+1}" for i in range(10)]
)

pca_df["target"] = df["target"]

# ==================================
# PCA VISUALIZATION
# ==================================

st.subheader("PCA Visualization")

fig3 = px.scatter(
    pca_df,
    x="PC1",
    y="PC2",
    color=pca_df["target"].astype(str),
    title="PC1 vs PC2"
)

st.plotly_chart(
    fig3,
    use_container_width=True
)

# ==================================
# EXPLAINED VARIANCE
# ==================================

st.subheader("Explained Variance")

variance_df = pd.DataFrame({
    "Component":[f"PC{i+1}" for i in range(10)],
    "Variance":pca.explained_variance_ratio_
})

fig4 = px.bar(
    variance_df,
    x="Component",
    y="Variance",
    title="Variance Explained"
)

st.plotly_chart(
    fig4,
    use_container_width=True
)

# ==================================
# FEATURE IMPORTANCE
# ==================================

st.subheader("Random Forest Importance")

importance_df = pd.DataFrame({
    "Feature":[f"PC{i+1}" for i in range(10)],
    "Importance":model.feature_importances_
})

fig5 = px.bar(
    importance_df.sort_values(
        by="Importance",
        ascending=False
    ),
    x="Feature",
    y="Importance"
)

st.plotly_chart(
    fig5,
    use_container_width=True
)

# ==================================
# PREDICTION SECTION
# ==================================

st.subheader("🔮 Make Prediction")

sample = df.drop(
    "target",
    axis=1
).iloc[0]

input_values = []

for col in sample.index:

    value = st.slider(
        col[:30],
        float(df[col].min()),
        float(df[col].max()),
        float(sample[col])
    )

    input_values.append(value)

if st.button("Predict"):

    arr = np.array(
        input_values
    ).reshape(1,-1)

    arr_scaled = scaler.transform(arr)

    arr_pca = pca.transform(
        arr_scaled
    )

    pred = model.predict(
        arr_pca
    )[0]

    if pred == 1:
        st.success(
            "Prediction: Benign"
        )
    else:
        st.error(
            "Prediction: Malignant"
        )
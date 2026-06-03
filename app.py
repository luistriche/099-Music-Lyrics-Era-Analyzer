"""
Music-Lyrics-Era-Analyzer
Lexical analysis and NLP of music lyrics across decades. Identifies linguistic evolution, themes, and cultural shifts.
---
Analizador-de-Liricas-Musicales
Análisis léxico y NLP de letras musicales a través de décadas. Identifica evolución lingüística, temas y cambios culturales.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score
import os

# ─── Page Config / Configuración ───
st.set_page_config(
    page_title="Music-Lyrics-Era-Analyzer",
    page_icon="📊",
    layout="wide"
)

# ─── Bilingual Title / Título Bilingüe ───
st.title(f"📊 Music-Lyrics-Era-Analyzer")
st.caption(f"_Analizador-de-Liricas-Musicales_")
st.markdown("---")

# ─── Sidebar / Barra Lateral ───
st.sidebar.header("⚙️ Controls / Controles")
lang = st.sidebar.radio("Language / Idioma", ["English", "Español"], index=0)

# ─── Data Loading / Carga ───
data_path = "data/music_lyrics_era_analyzer_data.csv"
if os.path.exists(data_path):
    df = pd.read_csv(data_path)
    if lang == "Español":
        st.sidebar.success(f"✅ Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")
    else:
        st.sidebar.success(f"✅ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
else:
    from data_gen import generate_data
    df = generate_data()
    if lang == "Español":
        st.sidebar.warning("⚠️ Datos generados sintéticamente")
    else:
        st.sidebar.warning("⚠️ Synthetic data generated")

# ─── Tabs / Pestañas ───
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Data / Datos",
    "📈 EDA",
    "🤖 Model / Modelo",
    "📊 Insights"
])

with tab1:
    col1, col2 = st.columns([3, 1])
    with col1:
        st.dataframe(df.head(100), use_container_width=True)
    with col2:
        st.metric("Rows / Filas", df.shape[0])
        st.metric("Columns / Columnas", df.shape[1])
        st.metric("Numeric / Numéricas", len(df.select_dtypes(include=[np.number]).columns))

with tab2:
    num_cols = df.select_dtypes(include=[np.number]).columns[:6]
    selected_col = st.selectbox(
        "Select column / Seleccionar columna",
        num_cols
    )
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots()
        sns.histplot(df[selected_col], kde=True, ax=ax)
        ax.set_title(f"Distribution / Distribución: {selected_col}")
        st.pyplot(fig)
    with col2:
        fig2, ax2 = plt.subplots()
        sns.boxplot(y=df[selected_col], ax=ax2)
        ax2.set_title(f"Boxplot: {selected_col}")
        st.pyplot(fig2)

    if len(num_cols) >= 2:
        st.subheader("Correlation Matrix / Matriz de Correlación")
        corr = df[num_cols].corr()
        fig3 = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", aspect="auto")
        st.plotly_chart(fig3, use_container_width=True)

with tab3:
    target_col = df.columns[-1]
    feature_cols = [c for c in df.columns if c != target_col and df[c].dtype in [np.int64, np.float64]]

    if len(feature_cols) > 0 and target_col in df.columns:
        X = df[feature_cols]
        y = df[target_col]

        test_size = st.slider("Test size / Tamaño de prueba", 0.1, 0.4, 0.2, 0.05)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        if y.nunique() <= 10:
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model_type = "Classifier / Clasificador"
        else:
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model_type = "Regressor / Regresor"

        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        if lang == "Español":
            st.success(f"✅ Modelo entrenado: {model_type}")
        else:
            st.success(f"✅ Model trained: {model_type}")

        col1, col2 = st.columns(2)
        with col1:
            if model_type.startswith("Classifier"):
                cm = confusion_matrix(y_test, y_pred)
                fig4 = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                                 labels=dict(x="Predicted / Predicho", y="True / Real"))
                st.plotly_chart(fig4, use_container_width=True)
            else:
                mse = mean_squared_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                st.metric("MSE", f"{mse:.4f}")
                st.metric("R² Score", f"{r2:.4f}")

        with col2:
            importances = pd.DataFrame({
                "feature": feature_cols,
                "importance": model.feature_importances_
            }).sort_values("importance", ascending=False).head(10)
            fig5 = px.bar(importances, x="importance", y="feature", orientation="h",
                          title="Feature Importance / Importancia")
            st.plotly_chart(fig5, use_container_width=True)

with tab4:
    st.markdown("### Key Insights / Hallazgos Clave")
    insights = [
        f"📌 **Data Volume / Volumen:** {df.shape[0]} records",
        f"📌 **Features / Variables:** {len(feature_cols)} numerical features",
    ]
    for ins in insights:
        st.markdown(ins)

st.markdown("---")
st.caption(f"Project 99 of 100 — Music-Lyrics-Era-Analyzer")
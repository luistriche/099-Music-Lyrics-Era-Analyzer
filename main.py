#!/usr/bin/env python3
"""
Music-Lyrics-Era-Analyzer
Lexical analysis and NLP of music lyrics across decades. Identifies linguistic evolution, themes, and cultural shifts.

Analizador-de-Liricas-Musicales
Análisis léxico y NLP de letras musicales a través de décadas. Identifica evolución lingüística, temas y cambios culturales.

Usage:
    python main.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score
import os
import sys

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)


def load_data():
    """Load or generate data / Cargar o generar datos"""
    data_path = "data/music_lyrics_era_analyzer_data.csv"
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        print(f"✅ Data loaded / Datos cargados: {df.shape}")
    else:
        from data_gen import generate_data
        df = generate_data()
        print(f"✅ Synthetic data generated / Datos sintéticos generados: {df.shape}")
    return df


def eda(df):
    """Exploratory Data Analysis / Análisis Exploratorio"""
    print("\n{'='*60}")
    print("📊 EXPLORATORY DATA ANALYSIS / ANÁLISIS EXPLORATORIO")
    print("=" * 60)
    print(f"\nShape: {df.shape}")
    print(f"\nColumns / Columnas: {list(df.columns)}")
    print(f"\nDescriptive Stats / Estadísticas Descriptivas:")
    print(df.describe())
    print(f"\nMissing Values / Valores Faltantes:")
    print(df.isnull().sum())

    # Save plots / Guardar gráficos
    num_cols = df.select_dtypes(include=[np.number]).columns[:4]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, col in zip(axes.ravel(), num_cols):
        sns.histplot(df[col], kde=True, ax=ax)
        ax.set_title(f"{col}")
    plt.tight_layout()
    plt.savefig("eda_distributions.png")
    print("\n✅ EDA plots saved / Gráficos EDA guardados")


def train_model(df):
    """Train ML model / Entrenar modelo ML"""
    target_col = df.columns[-1]
    feature_cols = [c for c in df.columns if c != target_col and df[c].dtype in [np.int64, np.float64]]

    if not feature_cols or target_col not in df.columns:
        print("⚠️ No suitable features/target found / No se encontraron features/target adecuados")
        return

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if y.nunique() <= 10:
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model_type = "Classifier"
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model_type = "Regressor"

    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    print(f"\n{'='*60}")
    print(f"🤖 MODEL RESULTS / RESULTADOS DEL MODELO ({model_type})")
    print("=" * 60)

    if model_type == "Classifier":
        print(f"\nClassification Report / Reporte de Clasificación:")
        print(classification_report(y_test, y_pred))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title("Confusion Matrix / Matriz de Confusión")
        plt.savefig("confusion_matrix.png")
        print("✅ Confusion matrix saved / Matriz de confusión guardada")
    else:
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        print(f"\nMSE: {mse:.4f}")
        print(f"R² Score: {r2:.4f}")

    # Feature importance
    importances = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    print(f"\nTop 5 Features / Características principales:")
    print(importances.head(5).to_string(index=False))

    plt.figure(figsize=(10, 6))
    sns.barplot(data=importances.head(10), x="importance", y="feature")
    plt.title("Feature Importance / Importancia de Características")
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    print("✅ Feature importance plot saved / Gráfico de importancia guardado")

    return model


def main():
    print(f"{'='*60}")
    print(f"🏷️  Music-Lyrics-Era-Analyzer")
    print(f"🏷️  Analizador-de-Liricas-Musicales")
    print("=" * 60)

    df = load_data()
    eda(df)
    train_model(df)

    print(f"\n{'='*60}")
    print("✅ Analysis complete / Análisis completo")
    print("=" * 60)


if __name__ == "__main__":
    main()
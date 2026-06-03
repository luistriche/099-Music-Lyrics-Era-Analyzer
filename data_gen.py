#!/usr/bin/env python3
"""
Synthetic data generator / Generador de datos sintéticos
for Music-Lyrics-Era-Analyzer / Analizador-de-Liricas-Musicales
"""

import pandas as pd
import numpy as np
import os

DATA_DIR = "data"


def generate_data(n_samples=500, random_state=42):
    """
    Generate synthetic dataset / Generar dataset sintético
    for Music-Lyrics-Era-Analyzer / Analizador-de-Liricas-Musicales
    """
    np.random.seed(random_state)

    data = {
        "id": range(1, n_samples + 1),
        "feature_1": np.random.normal(50, 15, n_samples),
        "feature_2": np.random.uniform(0, 100, n_samples),
        "feature_3": np.random.exponential(20, n_samples),
        "feature_4": np.random.normal(100, 25, n_samples),
        "feature_5": np.random.poisson(30, n_samples),
        "category": np.random.choice(["A", "B", "C", "D"], n_samples),
        "target": np.random.normal(75, 20, n_samples),
    }

    df = pd.DataFrame(data)
    df["target"] = (
        df["target"]
        + 0.3 * df["feature_1"]
        - 0.2 * df["feature_2"]
        + 0.1 * df["feature_4"]
        + np.random.normal(0, 5, n_samples)
    )

    os.makedirs(DATA_DIR, exist_ok=True)
    filepath = os.path.join(DATA_DIR, "music_lyrics_era_analyzer_data.csv")
    df.to_csv(filepath, index=False)
    print(f"✅ Data generated / Datos generados: {filepath}")
    return df


if __name__ == "__main__":
    df = generate_data()
    print(df.head())
    print(f"\nShape: {df.shape}")
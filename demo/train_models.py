"""Fit the two models the web demo uses and save them in demo/models.joblib.

Run it once before starting the demo:  python demo/train_models.py
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
DATA = HERE.parent / "data" / "diabetes_012_health_indicators_BRFSS2015.csv"

# Same cleaning and split as the notebook, so the demo trains on the same rows.
df = pd.read_csv(DATA)
df["Diabetes_binary"] = (df["Diabetes_012"] > 0).astype(int)  # 1 = prediabetes or diabetes
df = df.drop(columns="Diabetes_012").drop_duplicates()
X = df.drop(columns="Diabetes_binary")
y = df["Diabetes_binary"]
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Logistic regression needs scaled inputs. C=0.01 is the value the notebook picked.
lr = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(C=0.01, max_iter=2000))])
lr.fit(X_train, y_train)

# Gradient boosting with scikit-learn's default settings.
gb = HistGradientBoostingClassifier(random_state=42)
gb.fit(X_train, y_train)

saved = {"lr": lr, "gb": gb, "features": list(X.columns), "average": float(y_train.mean())}
joblib.dump(saved, HERE / "models.joblib")
print(f"Trained on {len(X_train):,} rows. Saved demo/models.joblib")

"""
====================================================
PROJECT 1: Customer Churn Prediction System
====================================================
Stack: Python, Scikit-learn, Pandas, Flask, JWT + OAuth
by Rajkumar Mouttoun, Data Scientist
====================================================
"""

# ── Dependencies ──────────────────────────────────────────────────────────────
# pip install scikit-learn pandas flask flask-jwt-extended authlib joblib

import os
import joblib
import pandas as pd
import numpy as np
from datetime import timedelta

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, accuracy_score
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from flask import Flask, request, jsonify
from flask_jwt_extended import (
    JWTManager, create_access_token,
    jwt_required, get_jwt_identity
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — DATA PREPARATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_sample_data(n_samples: int = 1000) -> pd.DataFrame:
    """
    Generate a synthetic telecom churn dataset.
    Replace this with real data loading (CSV / DB) in production.
    """
    np.random.seed(42)
    df = pd.DataFrame({
        "customer_id":       range(1, n_samples + 1),
        "tenure":            np.random.randint(1, 72, n_samples),
        "monthly_charges":   np.random.uniform(20, 120, n_samples).round(2),
        "total_charges":     np.random.uniform(100, 8000, n_samples).round(2),
        "num_support_calls": np.random.randint(0, 10, n_samples),
        "contract_type":     np.random.choice(["Month-to-month", "One year", "Two year"], n_samples),
        "payment_method":    np.random.choice(["Credit card", "Bank transfer", "Electronic check"], n_samples),
        "internet_service":  np.random.choice(["DSL", "Fiber optic", "No"], n_samples),
        "online_security":   np.random.choice(["Yes", "No"], n_samples),
        "tech_support":      np.random.choice(["Yes", "No"], n_samples),
    })

    # Synthetic churn logic — customers with short tenure & month-to-month contracts churn more
    churn_prob = (
        0.3
        + (df["tenure"] < 12).astype(float) * 0.3
        + (df["contract_type"] == "Month-to-month").astype(float) * 0.2
        + (df["num_support_calls"] > 5).astype(float) * 0.1
        - (df["online_security"] == "Yes").astype(float) * 0.1
    ).clip(0, 1)

    df["churn"] = (np.random.rand(n_samples) < churn_prob).astype(int)
    return df


def preprocess(df: pd.DataFrame):
    """
    Encode categoricals, scale numerics, split into train/test.
    Returns X_train, X_test, y_train, y_test, feature_names.
    """
    df = df.drop(columns=["customer_id"], errors="ignore")

    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    le = LabelEncoder()
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    X = df.drop(columns=["churn"])
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test, X.columns.tolist()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — MODEL TRAINING & EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def build_pipeline(model_type: str = "random_forest") -> Pipeline:
    """
    Return an sklearn Pipeline: impute → scale → model.
    model_type: 'random_forest' | 'logistic_regression'
    """
    models = {
        "random_forest":       RandomForestClassifier(n_estimators=100, random_state=42),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
    }
    clf = models.get(model_type, models["random_forest"])
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   clf),
    ])


def evaluate(pipeline: Pipeline, X_test, y_test) -> dict:
    """Return a dict of evaluation metrics."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    return {
        "accuracy":        round(accuracy_score(y_test, y_pred), 4),
        "roc_auc":         round(roc_auc_score(y_test, y_prob), 4),
        "classification_report": classification_report(y_test, y_pred),
        "confusion_matrix":      confusion_matrix(y_test, y_pred).tolist(),
    }


def train_and_save(model_path: str = "churn_model.joblib") -> dict:
    """Full training run. Returns evaluation metrics."""
    print("Generating data …")
    df = generate_sample_data(5000)

    print("Preprocessing …")
    X_train, X_test, y_train, y_test, features = preprocess(df)

    print("Training Random Forest …")
    pipeline = build_pipeline("random_forest")
    pipeline.fit(X_train, y_train)

    print("Evaluating …")
    metrics = evaluate(pipeline, X_test, y_test)
    print(f"  Accuracy : {metrics['accuracy']}")
    print(f"  ROC-AUC  : {metrics['roc_auc']}")
    print(metrics["classification_report"])

    joblib.dump({"pipeline": pipeline, "features": features}, model_path)
    print(f"Model saved → {model_path}")
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — FLASK API  (JWT + OAuth-ready)
# ══════════════════════════════════════════════════════════════════════════════

MODEL_PATH = "churn_model.joblib"

app = Flask(__name__)
app.config["JWT_SECRET_KEY"]        = os.environ.get("JWT_SECRET", "change-me-in-prod")
app.config["JWT_ACCESS_TOKEN_EXPIRES"] = timedelta(hours=1)
jwt = JWTManager(app)

# ── In-memory user store (replace with DB in production) ─────────────────────
USERS = {
    "admin": "password123",
    "analyst": "secret456",
}


# ── Auth endpoints ────────────────────────────────────────────────────────────

@app.route("/auth/login", methods=["POST"])
def login():
    """
    POST /auth/login
    Body: { "username": "admin", "password": "password123" }
    Returns a short-lived JWT access token.
    """
    data     = request.get_json() or {}
    username = data.get("username", "")
    password = data.get("password", "")

    if USERS.get(username) != password:
        return jsonify({"error": "Invalid credentials"}), 401

    token = create_access_token(identity=username)
    return jsonify({"access_token": token}), 200


@app.route("/auth/oauth/callback", methods=["GET"])
def oauth_callback():
    """
    Stub OAuth 2.0 callback.
    In production: exchange `code` for an access token via Authlib.
    """
    code = request.args.get("code", "")
    # TODO: exchange code with your OAuth provider (Google, GitHub, etc.)
    return jsonify({"message": "OAuth callback received", "code": code}), 200


# ── Prediction endpoint ───────────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
@jwt_required()
def predict():
    """
    POST /predict  (Bearer token required)
    Body: JSON object with customer features.
    Returns churn probability and a binary prediction.

    Example body:
    {
        "tenure": 5,
        "monthly_charges": 89.5,
        "total_charges": 450.0,
        "num_support_calls": 6,
        "contract_type": 0,
        "payment_method": 2,
        "internet_service": 1,
        "online_security": 0,
        "tech_support": 0
    }
    """
    if not os.path.exists(MODEL_PATH):
        return jsonify({"error": "Model not trained yet. Run train_and_save() first."}), 503

    artifact = joblib.load(MODEL_PATH)
    pipeline  = artifact["pipeline"]
    features  = artifact["features"]

    data = request.get_json() or {}
    try:
        row = pd.DataFrame([[data.get(f, 0) for f in features]], columns=features)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    prob = round(float(pipeline.predict_proba(row)[0][1]), 4)
    pred = int(pipeline.predict(row)[0])

    return jsonify({
        "churn_probability": prob,
        "will_churn":        bool(pred),
        "risk_level":        "High" if prob >= 0.7 else "Medium" if prob >= 0.4 else "Low",
        "requested_by":      get_jwt_identity(),
    }), 200


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_ready": os.path.exists(MODEL_PATH)}), 200


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Step 1 – Train (comment out after the first run)
    train_and_save(MODEL_PATH)

    # Step 2 – Start API server
    # Visit http://127.0.0.1:5000/health to verify
    print("\nStarting Flask API on http://127.0.0.1:5000 …")
    app.run(debug=True, port=5000)

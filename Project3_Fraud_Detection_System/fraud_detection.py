"""
====================================================
PROJECT 3: Fraud Detection System
====================================================
Stack: Python, TensorFlow, Scikit-learn
by Rajkumar Mouttoun, Data Scientist
====================================================
"""

# ── Dependencies ──────────────────────────────────────────────────────────────
# pip install tensorflow scikit-learn pandas numpy matplotlib seaborn joblib

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score
)
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE          # pip install imbalanced-learn

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — DATA GENERATION / LOADING
# ══════════════════════════════════════════════════════════════════════════════

def generate_sample_data(n_legit: int = 9700, n_fraud: int = 300) -> pd.DataFrame:
    """
    Simulates a credit-card-style transaction dataset (heavily imbalanced).
    In production replace with:
        df = pd.read_csv("creditcard.csv")   # Kaggle Credit Card Fraud dataset
    """
    np.random.seed(42)
    n = n_legit + n_fraud

    # Legitimate transactions
    legit = pd.DataFrame({
        "amount":            np.random.lognormal(mean=4.5, sigma=1.2, size=n_legit),
        "hour_of_day":       np.random.randint(6, 23, n_legit),
        "transactions_24h":  np.random.poisson(lam=3, size=n_legit),
        "dist_from_home_km": np.random.exponential(scale=15, size=n_legit),
        "is_foreign":        np.random.binomial(1, 0.05, n_legit),
        "is_online":         np.random.binomial(1, 0.4, n_legit),
        "merchant_risk":     np.random.uniform(0, 0.3, n_legit),
        "v1": np.random.normal(0, 1, n_legit),
        "v2": np.random.normal(0, 1, n_legit),
        "v3": np.random.normal(0, 1, n_legit),
        "label": 0,
    })

    # Fraudulent transactions (anomalous pattern)
    fraud = pd.DataFrame({
        "amount":            np.random.lognormal(mean=5.5, sigma=1.8, size=n_fraud),
        "hour_of_day":       np.random.choice([0, 1, 2, 3, 22, 23], n_fraud),
        "transactions_24h":  np.random.poisson(lam=12, size=n_fraud),
        "dist_from_home_km": np.random.exponential(scale=200, size=n_fraud),
        "is_foreign":        np.random.binomial(1, 0.55, n_fraud),
        "is_online":         np.random.binomial(1, 0.75, n_fraud),
        "merchant_risk":     np.random.uniform(0.5, 1.0, n_fraud),
        "v1": np.random.normal(-2, 2, n_fraud),
        "v2": np.random.normal(3,  2, n_fraud),
        "v3": np.random.normal(-1, 1.5, n_fraud),
        "label": 1,
    })

    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=42)
    print(f"Dataset: {len(df)} rows | Fraud rate: {df['label'].mean()*100:.2f}%")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — PREPROCESSING & CLASS BALANCING (SMOTE)
# ══════════════════════════════════════════════════════════════════════════════

def preprocess(df: pd.DataFrame):
    """
    Scale features, apply SMOTE to fix class imbalance, split data.
    Returns: X_train, X_test, y_train, y_test, scaler, feature_names
    """
    X = df.drop(columns=["label"])
    y = df["label"]
    feature_names = X.columns.tolist()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test  = scaler.transform(X_test_raw)

    print(f"Before SMOTE: {np.bincount(y_train)}")
    sm = SMOTE(random_state=42)
    X_train, y_train = sm.fit_resample(X_train, y_train)
    print(f"After  SMOTE: {np.bincount(y_train)}")

    return X_train, X_test, y_train.to_numpy() if hasattr(y_train, 'to_numpy') else y_train, y_test.to_numpy(), scaler, feature_names


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — MODEL A: DEEP NEURAL NETWORK (TensorFlow / Keras)
# ══════════════════════════════════════════════════════════════════════════════

def build_dnn(input_dim: int) -> keras.Model:
    """
    Feed-forward DNN with dropout for fraud classification.
    """
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ], name="fraud_dnn")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc"),
                 keras.metrics.Precision(name="precision"),
                 keras.metrics.Recall(name="recall")],
    )
    return model


def train_dnn(X_train, y_train, X_val, y_val,
              model_path: str = "fraud_dnn.keras") -> keras.Model:
    model = build_dnn(X_train.shape[1])
    model.summary()

    cbs = [
        callbacks.EarlyStopping(monitor="val_auc", patience=10,
                                restore_best_weights=True, mode="max"),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=5, verbose=1),
        callbacks.ModelCheckpoint(model_path, save_best_only=True,
                                  monitor="val_auc", mode="max"),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=60,
        batch_size=256,
        callbacks=cbs,
        verbose=1,
    )
    return model, history


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — MODEL B: ISOLATION FOREST (Unsupervised anomaly detection)
# ══════════════════════════════════════════════════════════════════════════════

def train_isolation_forest(X_train) -> IsolationForest:
    """
    Unsupervised anomaly detector — useful when labels are scarce.
    """
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.03,   # expected fraud rate
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_train)
    return iso


def iso_predict(iso: IsolationForest, X) -> np.ndarray:
    """Convert Isolation Forest output (-1 / +1) to binary labels (1 / 0)."""
    raw = iso.predict(X)
    return np.where(raw == -1, 1, 0)   # -1 = anomaly → fraud = 1


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — EVALUATION & PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_model(name: str, y_true, y_pred, y_prob=None):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(classification_report(y_true, y_pred, target_names=["Legit", "Fraud"]))
    if y_prob is not None:
        print(f"  ROC-AUC : {roc_auc_score(y_true, y_prob):.4f}")
        print(f"  Avg Prec: {average_precision_score(y_true, y_prob):.4f}")


def plot_confusion(y_true, y_pred, title: str = "Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Legit", "Fraud"],
                yticklabels=["Legit", "Fraud"])
    plt.title(title)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    fname = title.lower().replace(" ", "_") + ".png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Plot saved → {fname}")


def plot_roc_pr(y_true, y_prob, model_name: str = "DNN"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"{model_name} — ROC & Precision-Recall Curves", fontsize=14)

    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    ax1.plot(fpr, tpr, color="#534AB7", lw=2, label=f"AUC = {auc:.3f}")
    ax1.plot([0, 1], [0, 1], "k--", lw=1)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve")
    ax1.legend()

    # Precision-Recall
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    ax2.plot(rec, prec, color="#1D9E75", lw=2, label=f"AP = {ap:.3f}")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("roc_pr_curves.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Curves saved → roc_pr_curves.png")


def plot_training_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history["loss"],     label="Train Loss")
    ax1.plot(history.history["val_loss"], label="Val Loss")
    ax1.set_title("Loss")
    ax1.legend()

    ax2.plot(history.history["auc"],     label="Train AUC")
    ax2.plot(history.history["val_auc"], label="Val AUC")
    ax2.set_title("AUC")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150, bbox_inches="tight")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — INFERENCE HELPER
# ══════════════════════════════════════════════════════════════════════════════

def predict_transaction(transaction: dict,
                        model_path:  str = "fraud_dnn.keras",
                        scaler_path: str = "fraud_scaler.joblib") -> dict:
    """
    Predict whether a single transaction is fraudulent.

    Example:
        result = predict_transaction({
            "amount": 5000, "hour_of_day": 2, "transactions_24h": 15,
            "dist_from_home_km": 350, "is_foreign": 1, "is_online": 1,
            "merchant_risk": 0.9, "v1": -2.1, "v2": 3.5, "v3": -1.2
        })
    """
    feature_order = [
        "amount", "hour_of_day", "transactions_24h",
        "dist_from_home_km", "is_foreign", "is_online",
        "merchant_risk", "v1", "v2", "v3"
    ]
    scaler = joblib.load(scaler_path)
    model  = keras.models.load_model(model_path)

    row    = np.array([[transaction.get(f, 0) for f in feature_order]])
    scaled = scaler.transform(row)
    prob   = float(model.predict(scaled, verbose=0)[0][0])

    return {
        "fraud_probability": round(prob, 4),
        "is_fraud":          prob >= 0.5,
        "risk_level":        "High" if prob >= 0.7 else "Medium" if prob >= 0.4 else "Low",
        "action":            "BLOCK" if prob >= 0.7 else "REVIEW" if prob >= 0.4 else "ALLOW",
    }


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 1. Generate data
    df = generate_sample_data()

    # 2. Preprocess + SMOTE
    X_train, X_test, y_train, y_test, scaler, features = preprocess(df)

    # Save scaler for inference
    joblib.dump(scaler, "fraud_scaler.joblib")

    # Train/val split from already-SMOTEd training data
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42
    )

    # 3a. Train DNN
    print("\n--- Training Deep Neural Network ---")
    dnn, history = train_dnn(X_tr, y_tr, X_val, y_val)
    plot_training_history(history)

    y_prob_dnn  = dnn.predict(X_test, verbose=0).flatten()
    y_pred_dnn  = (y_prob_dnn >= 0.5).astype(int)
    evaluate_model("Deep Neural Network", y_test, y_pred_dnn, y_prob_dnn)
    plot_confusion(y_test, y_pred_dnn, "DNN Confusion Matrix")
    plot_roc_pr(y_test, y_prob_dnn, "DNN")

    # 3b. Train Isolation Forest (unsupervised baseline)
    print("\n--- Training Isolation Forest ---")
    iso         = train_isolation_forest(X_train)
    y_pred_iso  = iso_predict(iso, X_test)
    evaluate_model("Isolation Forest (unsupervised)", y_test, y_pred_iso)
    plot_confusion(y_test, y_pred_iso, "IsolationForest Confusion Matrix")

    # 4. Single inference demo
    sample_txn = {
        "amount": 4800, "hour_of_day": 2, "transactions_24h": 14,
        "dist_from_home_km": 420, "is_foreign": 1, "is_online": 1,
        "merchant_risk": 0.88, "v1": -2.5, "v2": 3.2, "v3": -1.0,
    }
    result = predict_transaction(sample_txn)
    print(f"\nTransaction result → {result}")

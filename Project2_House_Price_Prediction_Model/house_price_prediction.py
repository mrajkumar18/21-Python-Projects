"""
====================================================
PROJECT 2: House Price Prediction Model
====================================================
Stack: Python, XGBoost, Pandas, Jupyter-compatible
by Rajkumar Mouttoun, Data Scientist
====================================================
"""

# ── Dependencies ──────────────────────────────────────────────────────────────
# pip install xgboost pandas numpy scikit-learn matplotlib seaborn joblib

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

import xgboost as xgb


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — DATA GENERATION / LOADING
# ══════════════════════════════════════════════════════════════════════════════

def generate_sample_data(n: int = 1500) -> pd.DataFrame:
    """
    Synthetic housing dataset.
    In production replace with:
        df = pd.read_csv("house_prices.csv")   # Kaggle / local file
    """
    np.random.seed(42)
    neighborhoods = ["Downtown", "Suburbs", "Uptown", "Rural", "Waterfront"]
    conditions     = ["Excellent", "Good", "Fair", "Poor"]

    df = pd.DataFrame({
        "sqft_living":    np.random.randint(500, 6000, n),
        "sqft_lot":       np.random.randint(1000, 50000, n),
        "bedrooms":       np.random.randint(1, 8, n),
        "bathrooms":      np.random.randint(1, 5, n),
        "floors":         np.random.choice([1, 1.5, 2, 2.5, 3], n),
        "age_years":      np.random.randint(0, 100, n),
        "garage_spaces":  np.random.randint(0, 4, n),
        "has_pool":       np.random.randint(0, 2, n),
        "neighborhood":   np.random.choice(neighborhoods, n),
        "condition":      np.random.choice(conditions, n),
        "dist_to_city_km": np.random.uniform(0.5, 50, n).round(1),
    })

    # Realistic pricing formula
    neighborhood_factor = {
        "Downtown": 1.4, "Waterfront": 1.6,
        "Uptown": 1.2, "Suburbs": 1.0, "Rural": 0.7
    }
    condition_factor = {"Excellent": 1.15, "Good": 1.0, "Fair": 0.85, "Poor": 0.70}

    price = (
        df["sqft_living"] * 120
        + df["bedrooms"]  * 8_000
        + df["bathrooms"] * 5_000
        + df["garage_spaces"] * 10_000
        + df["has_pool"]  * 20_000
        - df["age_years"] * 500
        - df["dist_to_city_km"] * 1_200
        + np.random.normal(0, 15_000, n)
    )
    price *= df["neighborhood"].map(neighborhood_factor).values
    price *= df["condition"].map(condition_factor).values
    df["price"] = price.clip(50_000).round(-2)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — EXPLORATORY DATA ANALYSIS (EDA)
# ══════════════════════════════════════════════════════════════════════════════

def run_eda(df: pd.DataFrame, save_plots: bool = False):
    """
    Print summary stats and optionally save EDA plots.
    Works both in scripts and Jupyter notebooks.
    """
    print("=" * 55)
    print("DATASET OVERVIEW")
    print("=" * 55)
    print(df.shape)
    print(df.describe().round(2))
    print("\nMissing values:\n", df.isnull().sum())

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("House Price EDA", fontsize=16, fontweight="bold")

    # Price distribution
    axes[0, 0].hist(df["price"] / 1000, bins=40, color="#378ADD", edgecolor="white")
    axes[0, 0].set_title("Price Distribution ($ thousands)")
    axes[0, 0].set_xlabel("Price ($K)")

    # Price vs sqft
    axes[0, 1].scatter(df["sqft_living"], df["price"] / 1000,
                       alpha=0.4, color="#1D9E75", s=10)
    axes[0, 1].set_title("Price vs Living Area")
    axes[0, 1].set_xlabel("Sqft Living")
    axes[0, 1].set_ylabel("Price ($K)")

    # Avg price by neighborhood
    nb_avg = df.groupby("neighborhood")["price"].mean().sort_values() / 1000
    axes[0, 2].barh(nb_avg.index, nb_avg.values, color="#7F77DD")
    axes[0, 2].set_title("Avg Price by Neighborhood ($K)")

    # Correlation heatmap (numeric only)
    num_cols = df.select_dtypes(include=np.number).columns
    corr = df[num_cols].corr()
    sns.heatmap(corr, ax=axes[1, 0], cmap="coolwarm", annot=True,
                fmt=".2f", linewidths=0.5, annot_kws={"size": 8})
    axes[1, 0].set_title("Correlation Heatmap")

    # Boxplot price by condition
    conditions_order = ["Excellent", "Good", "Fair", "Poor"]
    df.boxplot(column="price", by="condition", ax=axes[1, 1],
               order=conditions_order)
    axes[1, 1].set_title("Price by Condition")
    axes[1, 1].set_xlabel("Condition")

    # Price vs age
    axes[1, 2].scatter(df["age_years"], df["price"] / 1000,
                       alpha=0.4, color="#D85A30", s=10)
    axes[1, 2].set_title("Price vs Age of House")
    axes[1, 2].set_xlabel("Age (years)")

    plt.tight_layout()
    if save_plots:
        plt.savefig("eda_plots.png", dpi=150, bbox_inches="tight")
        print("EDA plots saved → eda_plots.png")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features before modeling."""
    df = df.copy()
    df["price_per_sqft"]  = (df["price"] / df["sqft_living"]).round(2)
    df["total_rooms"]     = df["bedrooms"] + df["bathrooms"]
    df["lot_to_living"]   = (df["sqft_lot"] / df["sqft_living"]).round(3)
    df["is_new"]          = (df["age_years"] <= 5).astype(int)
    df["is_large"]        = (df["sqft_living"] > 3000).astype(int)

    # Encode categoricals
    le = LabelEncoder()
    for col in ["neighborhood", "condition"]:
        df[col] = le.fit_transform(df[col])

    return df


def prepare_xy(df: pd.DataFrame):
    """Split into feature matrix X and target y."""
    drop_cols = ["price", "price_per_sqft"]   # target leaks
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df["price"]
    return X, y


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — MODEL TRAINING (XGBoost)
# ══════════════════════════════════════════════════════════════════════════════

def build_xgb_model() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )


def evaluate_regression(y_true, y_pred) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {
        "MAE":  round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2":   round(r2, 4),
        "MAPE": round(mape, 2),
    }


def train_and_save(model_path: str = "house_price_model.joblib") -> dict:
    print("Generating data …")
    raw = generate_sample_data(3000)

    print("Engineering features …")
    df = engineer_features(raw)
    X, y = prepare_xy(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training XGBoost …")
    model = build_xgb_model()
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # Cross-validation
    kf     = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_r2  = cross_val_score(model, X_train, y_train, cv=kf, scoring="r2")
    print(f"  CV R² scores : {cv_r2.round(3)}")
    print(f"  Mean CV R²   : {cv_r2.mean():.4f}")

    y_pred  = model.predict(X_test)
    metrics = evaluate_regression(y_test, y_pred)
    print(f"\nTest-set metrics:")
    for k, v in metrics.items():
        print(f"  {k:5s}: {v}")

    # Feature importance plot
    plot_feature_importance(model, X.columns.tolist())

    artifact = {"model": model, "features": X.columns.tolist()}
    joblib.dump(artifact, model_path)
    print(f"\nModel saved → {model_path}")
    return metrics


def plot_feature_importance(model, feature_names: list, top_n: int = 12):
    imp = pd.Series(model.feature_importances_, index=feature_names)
    imp = imp.nlargest(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot(kind="barh", ax=ax, color="#534AB7")
    ax.set_title(f"Top {top_n} Feature Importances (XGBoost)")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Feature importance plot saved → feature_importance.png")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — INFERENCE HELPER
# ══════════════════════════════════════════════════════════════════════════════

def predict_price(features: dict, model_path: str = "house_price_model.joblib") -> dict:
    """
    Predict price for a single house.

    Example:
        result = predict_price({
            "sqft_living": 2000, "sqft_lot": 8000,
            "bedrooms": 3, "bathrooms": 2,
            "floors": 2, "age_years": 10,
            "garage_spaces": 1, "has_pool": 0,
            "neighborhood": 1, "condition": 1,
            "dist_to_city_km": 5.0,
            "total_rooms": 5, "lot_to_living": 4.0,
            "is_new": 0, "is_large": 0
        })
    """
    artifact = joblib.load(model_path)
    model    = artifact["model"]
    cols     = artifact["features"]

    row   = pd.DataFrame([[features.get(c, 0) for c in cols]], columns=cols)
    price = float(model.predict(row)[0])

    return {
        "predicted_price": round(price, -2),
        "price_formatted": f"${price:,.0f}",
    }


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 1. EDA
    df_raw = generate_sample_data(3000)
    run_eda(df_raw, save_plots=True)

    # 2. Train + evaluate
    metrics = train_and_save()

    # 3. Single prediction demo
    sample = {
        "sqft_living": 2200, "sqft_lot": 9000,
        "bedrooms": 3, "bathrooms": 2,
        "floors": 2, "age_years": 8,
        "garage_spaces": 2, "has_pool": 1,
        "neighborhood": 0, "condition": 1,
        "dist_to_city_km": 4.5,
        "total_rooms": 5, "lot_to_living": 4.09,
        "is_new": 0, "is_large": 0,
    }
    result = predict_price(sample)
    print(f"\nSample prediction → {result['price_formatted']}")

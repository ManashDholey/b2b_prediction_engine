from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble._forest import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.genmod.families import Gamma
from statsmodels.genmod.families.links import Log
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.regression.linear_model import GLS, OLS
from statsmodels.tools.tools import add_constant

RAW_COLS = [
    "customer_id",
    "territory",
    "recency_days",
    "order_count",
    "avg_order_value",
    "tenure_months",
]
FEATURES = [
    "recency_days",
    "order_count",
    "avg_order_value",
    "spend_per_order_log",
    "tenure_months",
]
BUNDLE_PATH = Path("artifacts/prediction_engine.joblib")


def build_synthetic_dataset(n_samples: int = 800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    territories = rng.choice(["US-EAST", "US-WEST", "US-CENTRAL"], size=n_samples)
    recency_days = rng.integers(1, 180, size=n_samples)
    order_count = rng.integers(1, 45, size=n_samples)
    avg_order_value = rng.lognormal(mean=8.2, sigma=0.55, size=n_samples)
    tenure_months = rng.integers(3, 60, size=n_samples)

    # Residual variance grows with avg_order_value (heteroscedasticity for GLS)
    base_rev = (
        1800
        + order_count * 620
        + avg_order_value * 1.4
        - recency_days * 45
        + tenure_months * 90
    )
    noise_scale = 0.12 * np.maximum(avg_order_value, 500.0)
    next_90d_revenue = np.clip(
        base_rev + rng.normal(0, noise_scale, size=n_samples), 100.0, None
    )

    # 1 = lapsed / win-back target, 0 = active expansion account
    logit = -1.6 + 0.035 * recency_days - 0.07 * order_count
    win_back_prob = 1.0 / (1.0 + np.exp(-logit))
    win_back_label = rng.binomial(1, win_back_prob)

    return pd.DataFrame(
        {
            "customer_id": np.arange(1001, 1001 + n_samples),
            "territory": territories,
            "recency_days": recency_days,
            "order_count": order_count,
            "avg_order_value": np.round(avg_order_value, 2),
            "tenure_months": tenure_months,
            "next_90d_revenue": np.round(next_90d_revenue, 2),
            "win_back_label": win_back_label,
        }
    )


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Shared feature engineering used by both offline training and online serving."""
    out = df.copy()
    out["recency_days"] = out["recency_days"].fillna(365).clip(lower=0)
    out["order_count"] = out["order_count"].fillna(0).clip(lower=0)
    out["avg_order_value"] = out["avg_order_value"].fillna(0.0).clip(lower=0.0)
    out["tenure_months"] = out["tenure_months"].fillna(1).clip(lower=0)
    out["spend_per_order_log"] = np.log1p(out["avg_order_value"])
    return out


def run_scipy_checks(df: pd.DataFrame) -> None:
    z_scores = np.abs(stats.zscore(df["avg_order_value"]))
    outlier_count = int((z_scores > 2.5).sum())

    lapsed_orders = df.loc[df["win_back_label"] == 1, "order_count"]
    active_orders = df.loc[df["win_back_label"] == 0, "order_count"]
    t_stat, p_val = stats.ttest_ind(lapsed_orders, active_orders, equal_var=False)

    print("=== 1. SciPy Statistical Diagnostics ===")
    print(f"Extreme avg_order_value outliers (|z| > 2.5): {outlier_count}")
    print(
        f"Welch t-test (order_count, win-back vs active): "
        f"t = {t_stat:.3f}, p = {p_val:.3e}"
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(rmse, 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def train_and_save_bundle(df: pd.DataFrame) -> None:
    featured = prepare_features(df)
    train_df, test_df = train_test_split(
        featured, test_size=0.2, random_state=42, stratify=featured["win_back_label"]
    )

    X_train_raw = train_df[FEATURES].to_numpy(dtype=float)
    X_test_raw = test_df[FEATURES].to_numpy(dtype=float)
    y_reg_train = train_df["next_90d_revenue"].to_numpy(dtype=float)
    y_reg_test = test_df["next_90d_revenue"].to_numpy(dtype=float)
    y_cls_train = train_df["win_back_label"].to_numpy(dtype=int)
    y_cls_test = test_df["win_back_label"].to_numpy(dtype=int)

    # Fit scaler strictly on training rows to avoid data leakage
    scaler = StandardScaler().fit(X_train_raw)
    X_train_scaled = scaler.transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    X_train_sm = add_constant(X_train_scaled, has_constant="add")
    X_test_sm = add_constant(X_test_scaled, has_constant="add")

    # Statistical models (Statsmodels)
    ols_model = OLS(y_reg_train, X_train_sm).fit()

    ols_resid_sq = np.maximum(ols_model.resid ** 2, 1.0)
    var_model = OLS(np.log(ols_resid_sq), X_train_sm).fit()
    sigma_train = np.exp(var_model.fittedvalues)
    gls_model = GLS(y_reg_train, X_train_sm, sigma=sigma_train).fit()

    glm_model = GLM(y_reg_train, X_train_sm, family=Gamma(link=Log())).fit()

    # Regularized and tree ML models (Scikit-learn)
    lasso_model = LassoCV(cv=5, random_state=42, max_iter=10000).fit(
        X_train_scaled, y_reg_train
    )
    enet_model = ElasticNetCV(
        l1_ratio=[0.2, 0.5, 0.8], cv=5, random_state=42, max_iter=10000
    ).fit(X_train_scaled, y_reg_train)
    rf_reg = RandomForestRegressor(
        n_estimators=150, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1
    ).fit(X_train_raw, y_reg_train)
    rf_cls = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ).fit(X_train_raw, y_cls_train)

    reg_preds = {
        "ols": np.clip(ols_model.predict(X_test_sm), 0, None),
        "gls": np.clip(gls_model.predict(X_test_sm), 0, None),
        "glm": np.clip(glm_model.predict(X_test_sm), 0, None),
        "lasso": np.clip(lasso_model.predict(X_test_scaled), 0, None),
        "elastic_net": np.clip(enet_model.predict(X_test_scaled), 0, None),
        "rf_reg": np.clip(rf_reg.predict(X_test_raw), 0, None),
    }

    print("\n=== 2. Regression Test Metrics (6 Models) ===")
    rows = [{"model": k, **regression_metrics(y_reg_test, v)} for k, v in reg_preds.items()]
    print(pd.DataFrame(rows).to_string(index=False))

    cls_probs = rf_cls.predict_proba(X_test_raw)[:, 1]
    cls_labels = (cls_probs >= 0.5).astype(int)
    print("\n=== 3. Classification Test Metrics (rf_cls) ===")
    print(
        f"ROC_AUC = {roc_auc_score(y_cls_test, cls_probs):.4f} | "
        f"F1 = {f1_score(y_cls_test, cls_labels):.4f}"
    )

    print("\n=== 4. Feature Signals (Explainability for Stakeholders) ===")
    coef_table = pd.DataFrame(
        {
            "feature": FEATURES,
            "lasso_coef": np.round(lasso_model.coef_, 2),
            "elastic_net_coef": np.round(enet_model.coef_, 2),
            "rf_cls_importance": np.round(rf_cls.feature_importances_, 3),
        }
    )
    print(coef_table.to_string(index=False))

    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "features": FEATURES,
            "scaler": scaler,
            "ols": ols_model,
            "gls": gls_model,
            "glm": glm_model,
            "lasso": lasso_model,
            "elastic_net": enet_model,
            "rf_reg": rf_reg,
            "rf_cls": rf_cls,
        },
        BUNDLE_PATH,
    )


def predict_new_accounts(
    new_df: pd.DataFrame, allowed_territory: str = "ALL"
) -> pd.DataFrame:
    """Online serving simulation: loads saved artifacts and enforces territory RBAC."""
    bundle = joblib.load(BUNDLE_PATH)
    scoped = (
        new_df.copy()
        if allowed_territory == "ALL"
        else new_df[new_df["territory"] == allowed_territory].copy()
    )
    featured = prepare_features(scoped)

    X_raw = featured[bundle["features"]].to_numpy(dtype=float)
    X_scaled = bundle["scaler"].transform(X_raw)
    X_sm = add_constant(X_scaled, has_constant="add")

    win_back_prob = bundle["rf_cls"].predict_proba(X_raw)[:, 1]
    out = scoped[["customer_id", "territory", "recency_days", "order_count"]].copy()
    out["ols_rev"] = np.round(np.clip(bundle["ols"].predict(X_sm), 0, None), 0)
    out["gls_rev"] = np.round(np.clip(bundle["gls"].predict(X_sm), 0, None), 0)
    out["glm_rev"] = np.round(np.clip(bundle["glm"].predict(X_sm), 0, None), 0)
    out["lasso_rev"] = np.round(np.clip(bundle["lasso"].predict(X_scaled), 0, None), 0)
    out["enet_rev"] = np.round(
        np.clip(bundle["elastic_net"].predict(X_scaled), 0, None), 0
    )
    out["rf_rev"] = np.round(np.clip(bundle["rf_reg"].predict(X_raw), 0, None), 0)
    out["win_back_prob"] = np.round(win_back_prob, 3)
    out["action"] = np.where(win_back_prob >= 0.60, "Win-Back", "Expand")
    return out


if __name__ == "__main__":
    dataset = build_synthetic_dataset()
    run_scipy_checks(dataset)
    train_and_save_bundle(dataset)

    unseen_accounts = pd.DataFrame(
        [
            [2001, "US-EAST", 120, 4, 3200.0, 18],
            [2002, "US-WEST", 12, 28, 7400.0, 42],
            [2003, "US-CENTRAL", 75, 9, 4800.0, 24],
        ],
        columns=RAW_COLS,
    )
    print("\n=== 5. Online Inference (Manager View: territory=ALL) ===")
    print(predict_new_accounts(unseen_accounts, "ALL").to_string(index=False))

    print("\n=== 6. Online Inference (Sales Rep JWT Scope: territory=US-EAST) ===")
    print(predict_new_accounts(unseen_accounts, "US-EAST").to_string(index=False))

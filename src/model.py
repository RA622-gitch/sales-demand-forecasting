"""The model.

Replace or extend this file with your own estimator. The interface the pipeline
expects:

    metrics = model.fit(X, y)   → dict of evaluation metrics
    preds   = model.predict(X)  → np.ndarray of predictions

The default is a scikit-learn Pipeline combining automatic preprocessing
(StandardScaler for numeric columns, OneHotEncoder for categoricals) with a
LinearRegression estimator. Swap the estimator in _build_estimator() to change
the algorithm without touching anything else.

Common swaps:
  Regression     → Ridge, Lasso, RandomForestRegressor, XGBRegressor, LGBMRegressor
  Classification → LogisticRegression, RandomForestClassifier, XGBClassifier, LGBMClassifier
  Unsupervised   → KMeans, DBSCAN (skip fit(X, y) — call fit(X) directly on the estimator)
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

MODEL_DIR = Path("data")
MODEL_PATH = MODEL_DIR / "model.joblib"


class Model:
    """sklearn Pipeline: auto-preprocessing + configurable estimator.

    Works out of the box for numeric-only, categorical-only, or mixed-type
    feature matrices without any manual column configuration.
    """

    def __init__(self) -> None:
        self._pipeline = _build_pipeline()
        self._fitted = False

    # ------------------------------------------------------------------
    # Pipeline interface
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        """Fit on (X, y) and return held-out validation metrics.

        Args:
            X: feature DataFrame (any mix of numeric and string columns).
            y: target Series (numeric for regression, string/int for classification).

        Returns:
            dict of metric name → value evaluated on the held-out split.
        """
        from src import settings  # local import to keep Model decoupled from settings

        X_train, X_val, y_train, y_val = train_test_split(
            X, y,
            test_size=settings.TEST_SIZE,
            random_state=settings.RANDOM_STATE,
        )

        self._pipeline.fit(X_train, y_train)
        self._fitted = True

        y_pred = self._pipeline.predict(X_val)
        metrics = _evaluate(y_val.to_numpy(), y_pred)
        logger.info("Val metrics: %s", metrics)
        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return predictions for every row in X.

        Args:
            X: feature DataFrame with the same columns seen during fit().

        Returns:
            1-D numpy array of predictions.
        """
        if not self._fitted:
            raise RuntimeError("Call .fit() before .predict().")
        return self._pipeline.predict(X)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path | None = None) -> None:
        """Serialise the fitted pipeline to disk with joblib."""
        dest = path or MODEL_PATH
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._pipeline, dest)
        logger.info("Saved model → %s", dest)

    @classmethod
    def load(cls, path: Path | None = None) -> "Model":
        """Load a previously saved pipeline from disk."""
        src_path = path or MODEL_PATH
        m = cls()
        m._pipeline = joblib.load(src_path)
        m._fitted = True
        return m


# ------------------------------------------------------------------
# MLflow helper — opt-in experiment tracking
# ------------------------------------------------------------------

def train_with_tracking(
    X: pd.DataFrame, y: pd.Series
) -> tuple[Model, dict[str, float]]:
    """Train a Model and log params + metrics to MLflow.

    Call this from main.py instead of constructing Model() directly when you
    want experiment tracking. Writes runs to the URI in settings.MLFLOW_TRACKING_URI
    (default: local mlruns/ directory).

    Returns:
        (fitted model, metrics dict)
    """
    import mlflow  # lazy import — keeps mlflow optional for basic usage

    from src import settings

    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run():
        mlflow.log_params({
            "estimator": type(_build_estimator()).__name__,
            "test_size": settings.TEST_SIZE,
            "n_features": X.shape[1],
            "n_samples": len(X),
        })
        model = Model()
        metrics = model.fit(X, y)
        mlflow.log_metrics(metrics)

    return model, metrics


# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------

def _build_pipeline() -> Pipeline:
    """Assemble the full preprocessing + estimator Pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                make_column_selector(dtype_include=np.number),
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                make_column_selector(dtype_include=object),
            ),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("estimator", _build_estimator()),
    ])


def _build_estimator():
    """Return the sklearn estimator. Swap this line to change the algorithm."""
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(n_estimators=100, random_state=42)
    # ── Regression alternatives ───────────────────────────────────────
    # from sklearn.linear_model import Ridge, Lasso
    # return Ridge(alpha=1.0)
    # from sklearn.ensemble import RandomForestRegressor
    # return RandomForestRegressor(n_estimators=100, random_state=42)
    # from xgboost import XGBRegressor
    # return XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    # from lightgbm import LGBMRegressor
    # return LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    # ── Classification alternatives ───────────────────────────────────
    # from sklearn.linear_model import LogisticRegression
    # return LogisticRegression(max_iter=1000)
    # from sklearn.ensemble import RandomForestClassifier
    # return RandomForestClassifier(n_estimators=100, random_state=42)
    # from xgboost import XGBClassifier
    # return XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42)


def _evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute metrics appropriate for the target dtype."""
    if np.issubdtype(y_true.dtype, np.number):
        return {
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": float(r2_score(y_true, y_pred)),
        }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
    }


def get_available_estimators() -> dict[str, object]:
    """Return a dict of estimator_name -> unfitted sklearn-compatible estimator."""
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    estimators: dict[str, object] = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    }
    try:
        from xgboost import XGBRegressor

        estimators["XGBoost"] = XGBRegressor(
            n_estimators=100, learning_rate=0.1, random_state=42, verbosity=0
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMRegressor

        estimators["LightGBM"] = LGBMRegressor(
            n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1
        )
    except ImportError:
        pass

    return estimators


def compare_models(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, dict[str, "Model"]]:
    """Train and evaluate all available estimators on the same train/val split.

    Returns:
        (results_df sorted by lowest RMSE, dict of model_name -> fitted Model)
    """
    import time

    from src import settings

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=settings.TEST_SIZE,
        random_state=settings.RANDOM_STATE,
    )

    records: list[dict[str, float | str]] = []
    fitted_models: dict[str, Model] = {}

    for name, estimator in get_available_estimators().items():
        preprocessor = _build_pipeline().named_steps["preprocessor"]
        pipe = Pipeline([("preprocessor", preprocessor), ("estimator", estimator)])

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        y_pred = pipe.predict(X_val)
        metrics = _evaluate(y_val.to_numpy(), y_pred)

        m = Model()
        m._pipeline = pipe
        m._fitted = True
        fitted_models[name] = m

        records.append(
            {
                "Model": name,
                "MAE": round(metrics["mae"], 3),
                "RMSE": round(metrics["rmse"], 3),
                "R2": round(metrics["r2"], 4),
                "Train Time (s)": round(elapsed, 3),
            }
        )

    results_df = pd.DataFrame(records).sort_values("RMSE", ascending=True).reset_index(drop=True)
    return results_df, fitted_models


def get_feature_importance(model: "Model") -> pd.DataFrame:
    """Extract normalized feature importances from the fitted pipeline."""
    preprocessor = model._pipeline.named_steps["preprocessor"]
    estimator = model._pipeline.named_steps["estimator"]

    raw_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.split("__", 1)[1] if "__" in name else name for name in raw_names
    ]

    if hasattr(estimator, "feature_importances_"):
        raw_imp = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw_imp = np.abs(np.asarray(estimator.coef_, dtype=float)).ravel()
    else:
        return pd.DataFrame(columns=["Feature", "Importance", "Importance (%)"])

    total = raw_imp.sum()
    norm_imp = raw_imp / total if total > 0 else raw_imp

    imp_df = (
        pd.DataFrame(
            {
                "Feature": clean_names,
                "Importance": np.round(norm_imp, 4),
                "Importance (%)": np.round(norm_imp * 100.0, 2),
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    return imp_df


def evaluate_on_validation(
    model: "Model", X: pd.DataFrame, y: pd.Series
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate a fitted Model on the standard validation split and return actual vs predicted."""
    from src import settings

    _, X_val, _, y_val = train_test_split(
        X,
        y,
        test_size=settings.TEST_SIZE,
        random_state=settings.RANDOM_STATE,
    )
    y_pred = model.predict(X_val)
    metrics = _evaluate(y_val.to_numpy(), y_pred)
    eval_df = pd.DataFrame(
        {
            "Actual": y_val.to_numpy(),
            "Predicted": np.round(y_pred, 2),
        }
    )
    return metrics, eval_df


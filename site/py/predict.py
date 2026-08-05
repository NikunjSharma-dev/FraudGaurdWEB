"""
Browser ML prediction module, adapted from backend/app/ml/predict.py.

The ensemble and decisions are unchanged. XGBoost's native pred_contribs
replaces shap.TreeExplainer because shap is unavailable in Pyodide.
"""
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_PATH = ROOT_DIR / "data" / "engineered_data.csv"

FEATURE_COLUMNS = [
    "amount", "geo_velocity", "tx_count_10m",
    "hour_of_day", "is_weekend", "amount_z_score",
]


@dataclass
class FraudPrediction:
    """Fully typed result from a single inference run."""
    risk_score: float
    action: str
    is_fraudulent: bool
    iso_anomaly: int
    xgb_probability: float
    explanation: dict[str, float] = field(default_factory=dict)


class FraudPredictor:
    """StandardScaler -> IsolationForest -> XGBoost fraud ensemble."""
    _iso_forest = None
    _xgb_model = None
    _scaler = None
    _feature_columns = None
    model_source = None
    load_error = None

    @classmethod
    def load(cls) -> str:
        """Load artifacts, retraining with the canonical parameters on any failure."""
        if cls._iso_forest is not None:
            return cls.model_source

        try:
            cls._scaler = joblib.load(MODELS_DIR / "scaler.pkl")
            cls._iso_forest = joblib.load(MODELS_DIR / "isolation_forest.pkl")
            cls._xgb_model = joblib.load(MODELS_DIR / "xgboost_classifier.pkl")
            cls._feature_columns = joblib.load(MODELS_DIR / "feature_columns.pkl")
            cls.model_source = "loaded"
        except Exception as exc:
            cls.load_error = f"{type(exc).__name__}: {exc}"
            cls._iso_forest = None
            cls._xgb_model = None
            cls._scaler = None
            cls._feature_columns = None
            cls._retrain()
            cls.model_source = "retrained"
        return cls.model_source

    @classmethod
    def _retrain(cls) -> None:
        """Same feature columns, split, and model parameters as backend train.py."""
        df = pd.read_csv(DATA_PATH)
        X = df[FEATURE_COLUMNS].values
        y = df["Class"].values

        cls._scaler = StandardScaler()
        X_scaled = cls._scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, stratify=y, random_state=42
        )

        cls._iso_forest = IsolationForest(
            n_estimators=200,
            contamination=0.017,
            random_state=42,
            n_jobs=-1,
        )
        cls._iso_forest.fit(X_train)

        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        cls._xgb_model = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            use_label_encoder=False,
            eval_metric="auc",
            random_state=42,
            n_jobs=-1,
        )
        cls._xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )
        cls._feature_columns = list(FEATURE_COLUMNS)

    @classmethod
    def is_loaded(cls) -> bool:
        return cls._iso_forest is not None

    @classmethod
    def predict(cls, features_df: pd.DataFrame) -> FraudPrediction:
        if not cls.is_loaded():
            raise RuntimeError("FraudPredictor.load() must be called before predict().")

        X_scaled = cls._scaler.transform(features_df)
        iso_result = int(cls._iso_forest.predict(X_scaled)[0])
        is_anomaly = iso_result == -1
        xgb_proba = float(cls._xgb_model.predict_proba(X_scaled)[0][1])

        iso_bump = 0.20 if is_anomaly else 0.0
        risk_score = round(min(0.80 * xgb_proba + iso_bump, 0.99), 4)

        if risk_score > 0.85:
            action = "Awaiting Verification"
        elif risk_score > 0.60:
            action = "Declined"
        else:
            action = "Approved"

        booster = cls._xgb_model.get_booster()
        matrix = xgboost.DMatrix(
            X_scaled,
            feature_names=list(cls._feature_columns),
        )
        values = booster.predict(matrix, pred_contribs=True)[0][:-1]
        explanation = {
            col: round(float(val), 5)
            for col, val in zip(cls._feature_columns, values)
        }

        return FraudPrediction(
            risk_score=risk_score,
            action=action,
            is_fraudulent=(action != "Approved"),
            iso_anomaly=iso_result,
            xgb_probability=round(xgb_proba, 4),
            explanation=explanation,
        )

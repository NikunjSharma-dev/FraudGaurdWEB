# FraudGuard browser port
- PostgreSQL became in-browser SQLite with the same hard-rule trigger semantics.
- Redis became an async-compatible in-memory store with real lazy TTL expiry.
- `shap.TreeExplainer` became XGBoost-native `pred_contribs` SHAP values.
- FastAPI endpoints became direct Pyodide calls; scoring, features, thresholds, ledger rules, and MFA remain the original logic.

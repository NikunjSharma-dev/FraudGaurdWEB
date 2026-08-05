"""Browser orchestrator port of the original FraudService."""
import json
import secrets
from datetime import datetime
from math import asin, cos, radians, sin, sqrt

import pandas as pd

from memory_store import MemoryStore
from predict import FraudPredictor, FraudPrediction


_memory_store = MemoryStore()


def get_redis() -> MemoryStore:
    return _memory_store


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * R * asin(sqrt(max(a, 0.0)))


class FraudService:
    _models_loaded = False
    _last_prediction = None

    @classmethod
    def load_models(cls) -> str:
        if cls._models_loaded:
            return FraudPredictor.model_source
        source = FraudPredictor.load()
        cls._models_loaded = FraudPredictor.is_loaded()
        return source

    @classmethod
    async def _read_account_context(cls, account_id: str) -> dict:
        raw = await get_redis().get(f"ctx:{account_id}")
        return json.loads(raw) if raw else {}

    @classmethod
    async def _write_account_context(
        cls, account_id: str, amount: float, lat: float, lon: float, prev_ctx: dict
    ) -> None:
        prev_avg = prev_ctx.get("amount_avg", amount)
        prev_std = prev_ctx.get("amount_std", 0.0)

        alpha = 0.15
        new_avg = alpha * amount + (1 - alpha) * prev_avg
        new_std = max(alpha * abs(amount - prev_avg) + (1 - alpha) * prev_std, 1.0)

        ctx = {
            "last_lat": lat,
            "last_lon": lon,
            "last_tx_ts": datetime.now().timestamp(),
            "amount_avg": round(new_avg, 4),
            "amount_std": round(new_std, 4),
        }
        await get_redis().setex(f"ctx:{account_id}", 604_800, json.dumps(ctx))

    @classmethod
    async def _get_tx_count_10m(cls, account_id: str) -> int:
        key = f"txcount10m:{account_id}"
        count = await get_redis().incr(key)
        if count == 1:
            await get_redis().expire(key, 600)
        return int(count)

    @classmethod
    async def _build_features(
        cls, account_id: str, amount: float, lat: float, lon: float
    ) -> tuple[pd.DataFrame, dict]:
        ctx = await cls._read_account_context(account_id)
        tx_count_10m = await cls._get_tx_count_10m(account_id)
        now = datetime.now()

        geo_velocity = 0.0
        time_since_last_tx = 86_400.0
        if ctx.get("last_lat") is not None and ctx.get("last_tx_ts") is not None:
            dist_km = _haversine_km(ctx["last_lat"], ctx["last_lon"], lat, lon)
            elapsed_sec = max(now.timestamp() - ctx["last_tx_ts"], 1.0)
            elapsed_hr = elapsed_sec / 3600.0
            geo_velocity = min(dist_km / elapsed_hr, 2000.0)
            time_since_last_tx = elapsed_sec

        acct_avg = ctx.get("amount_avg", amount)
        acct_std = max(ctx.get("amount_std", 1.0), 1.0)
        amount_z_score = (amount - acct_avg) / acct_std

        features = {
            "amount": amount,
            "geo_velocity": round(geo_velocity, 4),
            "tx_count_10m": tx_count_10m,
            "hour_of_day": now.hour,
            "is_weekend": int(now.weekday() >= 5),
            "amount_z_score": round(amount_z_score, 4),
            "time_since_last_tx": round(time_since_last_tx, 4),
        }
        feature_cols = FraudPredictor._feature_columns or list(features.keys())
        for col in feature_cols:
            features.setdefault(col, 0.0)

        return pd.DataFrame([features])[feature_cols], ctx

    @classmethod
    def _run_inference(cls, df: pd.DataFrame) -> FraudPrediction:
        return FraudPredictor.predict(df)

    @classmethod
    async def evaluate_transaction(
        cls, account_id: str, amount: float, lat: float, lon: float
    ) -> tuple[float, str, dict]:
        if not cls._models_loaded:
            return 0.0, "Approved", {}

        feature_df, prev_ctx = await cls._build_features(account_id, amount, lat, lon)
        # Pyodide is single-threaded; run inference directly on its browser worker.
        result = cls._run_inference(feature_df)
        cls._last_prediction = result

        # Awaiting this tiny in-memory write makes burst behavior deterministic in-browser.
        await cls._write_account_context(account_id, amount, lat, lon, prev_ctx)
        return result.risk_score, result.action, result.explanation

    @classmethod
    async def generate_otp(cls, transaction_id: str) -> str:
        otp = str(secrets.randbelow(900_000) + 100_000)
        await get_redis().setex(f"otp:{transaction_id}", 300, otp)
        return otp

    @classmethod
    async def verify_otp(cls, transaction_id: str, submitted: str) -> bool:
        stored = await get_redis().get(f"otp:{transaction_id}")
        if not stored:
            return False
        if stored == submitted:
            await get_redis().delete(f"otp:{transaction_id}")
            return True
        return False

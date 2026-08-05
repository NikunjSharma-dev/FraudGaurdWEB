"""JSON-friendly browser facade mirroring the FastAPI transaction/admin/account flows."""
import random
import re

from fraud_service import FraudService
from ledger import TriggerDecline, ledger
from predict import FraudPredictor


def initialize():
    source = FraudService.load_models()
    return {
        "model_source": source,
        "load_error": FraudPredictor.load_error,
        "accounts": ledger.list_accounts(),
    }


def _validate_transaction(account_id, amount, lat, lon):
    if not account_id:
        raise ValueError("Account ID is required.")
    amount = round(float(amount), 2)
    lat, lon = float(lat), float(lon)
    if amount <= 0:
        raise ValueError("Amount must be strictly positive.")
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError("Invalid latitude or longitude.")
    return amount, lat, lon


async def submit_transaction(account_id, amount, lat, lon):
    amount, lat, lon = _validate_transaction(account_id, amount, lat, lon)

    pending = ledger.find_pending(account_id)
    if pending:
        return {
            "transaction_id": pending["id"],
            "status": "Awaiting Verification",
            "risk_score": float(pending["risk_score"] or 0),
            "message": "SECURITY LOCK: Complete pending MFA challenge first.",
            "server_log": [],
        }

    try:
        transaction = ledger.create_transaction(account_id, amount, lat, lon)
    except TriggerDecline as exc:
        tx = exc.transaction
        return {
            "transaction_id": tx["id"],
            "status": "Declined",
            "risk_score": 0.0,
            "xgb_probability": None,
            "iso_anomaly": None,
            "explanation": {},
            "message": f"Blocked by SQLite Ledger Rules. {tx['trigger_reason']}",
            "server_log": [],
        }

    risk_score, ml_status, explanation = await FraudService.evaluate_transaction(
        account_id=account_id, amount=amount, lat=lat, lon=lon
    )
    prediction = FraudService._last_prediction
    server_log = []

    if ml_status == "Awaiting Verification":
        otp = await FraudService.generate_otp(transaction["id"])
        server_log.append(
            f"OTP issued for {transaction['id'][:8]}: {otp} (expires in 300s)"
        )

    ledger.update_transaction_status(
        transaction["id"], ml_status,
        is_fraudulent=(ml_status != "Approved"),
        risk_score=risk_score,
    )
    if ml_status != "Approved":
        ledger.record_event(
            transaction["id"], "ML_FLAG", "Approved", ml_status,
            f"Ensemble risk score: {risk_score:.4f}",
        )

    return {
        "transaction_id": transaction["id"],
        "status": ml_status,
        "risk_score": risk_score,
        "xgb_probability": prediction.xgb_probability if prediction else 0.0,
        "iso_anomaly": prediction.iso_anomaly if prediction else 1,
        "explanation": explanation or {},
        "message": "Processed successfully.",
        "server_log": server_log,
    }


async def verify_otp(transaction_id, otp):
    transaction = ledger.get_transaction(transaction_id)
    if not transaction:
        return {"status": "Error", "message": "Transaction not found.", "server_log": []}
    if transaction["status"] != "Awaiting Verification":
        return {
            "transaction_id": transaction_id,
            "status": "Error",
            "message": "Transaction does not require verification.",
            "server_log": [],
        }
    if not re.fullmatch(r"\d{6}", str(otp)):
        return {
            "transaction_id": transaction_id,
            "status": "Error",
            "message": "OTP must be exactly 6 digits.",
            "server_log": [],
        }

    is_valid = await FraudService.verify_otp(transaction_id, str(otp))
    if is_valid:
        ledger.update_transaction_status(
            transaction_id, "Verified", False, float(transaction["risk_score"] or 0)
        )
        ledger.record_event(
            transaction_id, "MFA_VERIFIED", "Awaiting Verification", "Verified",
            "Single-use OTP accepted.",
        )
        return {
            "transaction_id": transaction_id,
            "status": "Verified",
            "message": "Identity confirmed. Transaction approved.",
            "server_log": [f"OTP accepted for {transaction_id[:8]}; token consumed."],
        }

    ledger.update_transaction_status(
        transaction_id, "Declined", True, float(transaction["risk_score"] or 0)
    )
    ledger.record_event(
        transaction_id, "MFA_FAILED", "Awaiting Verification", "Declined",
        "Invalid or expired OTP.",
    )
    return {
        "transaction_id": transaction_id,
        "status": "Declined",
        "message": "Invalid or expired OTP. Transaction terminated.",
        "server_log": [f"OTP rejected for {transaction_id[:8]}."],
    }


async def resend_otp(transaction_id):
    transaction = ledger.get_transaction(transaction_id)
    if not transaction:
        return {"status": "Error", "message": "Transaction not found.", "server_log": []}
    if transaction["status"] != "Awaiting Verification":
        return {
            "status": "Error",
            "message": "Transaction does not require verification.",
            "server_log": [],
        }
    otp = await FraudService.generate_otp(transaction_id)
    ledger.record_event(
        transaction_id, "OTP_RESENT", "Awaiting Verification", "Awaiting Verification",
        "OTP regenerated; expiry reset to 300 seconds.",
    )
    return {
        "status": "Success",
        "message": "New OTP generated successfully.",
        "server_log": [f"New OTP for {transaction_id[:8]}: {otp} (expires in 300s)"],
    }


async def ledger_summary():
    return ledger.ledger_summary()


async def list_accounts(search=None):
    return ledger.list_accounts(search=search)


async def create_account(full_name, email, phone, kyc_document):
    if len(str(full_name).strip()) < 2 or not email or not phone:
        return {"status": "Error", "message": "Name, email, and phone are required."}

    while True:
        account_id = f"ACC{random.randint(10000, 99999)}"
        if not any(row["account_id"] == account_id for row in ledger.list_accounts()):
            break
    ledger.create_account(account_id, full_name.strip(), email.strip(), phone.strip(), kyc_document)
    return {
        "status": "Success",
        "account_id": account_id,
        "message": f"Welcome {full_name.strip()}! Your account has been provisioned.",
    }


async def get_audit_log(limit=50):
    return ledger.audit_log(limit)

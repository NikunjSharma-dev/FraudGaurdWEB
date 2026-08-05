"""In-browser SQLite ledger ported from docker/init.sql and LedgerService."""
import sqlite3
import uuid
from datetime import datetime, timezone


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


class TriggerDecline(Exception):
    def __init__(self, transaction):
        super().__init__(transaction["trigger_reason"])
        self.transaction = transaction


class Ledger:
    def __init__(self):
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self._create_schema()
        self._seed_accounts()

    def _create_schema(self):
        self.db.executescript("""
            CREATE TABLE accounts (
                account_id TEXT PRIMARY KEY,
                owner_name TEXT NOT NULL,
                full_name TEXT,
                email TEXT,
                phone TEXT,
                kyc_document TEXT,
                status TEXT DEFAULT 'Active'
                    CHECK (status IN ('Active', 'Suspended', 'Closed', 'Blocked')),
                daily_limit REAL DEFAULT 500000.00,
                created_at TEXT NOT NULL
            );

            CREATE TABLE transactions (
                id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL REFERENCES accounts(account_id),
                amount REAL NOT NULL CHECK (amount > 0),
                status TEXT DEFAULT 'Pending'
                    CHECK (status IN ('Pending', 'Approved', 'Declined',
                                      'Awaiting Verification', 'Verified')),
                is_fraudulent INTEGER DEFAULT 0,
                risk_score REAL DEFAULT 0.0,
                latitude REAL,
                longitude REAL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                old_status TEXT,
                new_status TEXT,
                notes TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX idx_txn_account_id ON transactions(account_id);
            CREATE INDEX idx_txn_status ON transactions(status);
            CREATE INDEX idx_txn_created_at ON transactions(created_at DESC);
            CREATE INDEX idx_audit_created_at ON audit_log(created_at DESC);

            CREATE TRIGGER txn_limit_trigger
            BEFORE INSERT ON transactions
            FOR EACH ROW WHEN NEW.status = 'Pending'
            BEGIN
                SELECT CASE WHEN NOT EXISTS (
                    SELECT 1 FROM accounts WHERE account_id = NEW.account_id
                ) THEN RAISE(ABORT, 'ACCOUNT_NOT_FOUND') END;

                SELECT CASE WHEN (
                    SELECT status FROM accounts WHERE account_id = NEW.account_id
                ) IN ('Suspended', 'Closed', 'Blocked')
                THEN RAISE(ABORT, 'ACCOUNT_RESTRICTED') END;

                SELECT CASE WHEN NEW.amount > (
                    SELECT daily_limit FROM accounts WHERE account_id = NEW.account_id
                ) THEN RAISE(ABORT, 'SINGLE_TRANSACTION_LIMIT') END;

                SELECT CASE WHEN NEW.amount + COALESCE((
                    SELECT SUM(amount) FROM transactions
                    WHERE account_id = NEW.account_id
                      AND status IN ('Approved', 'Awaiting Verification', 'Verified')
                      AND date(created_at) = date('now')
                ), 0) > (
                    SELECT daily_limit FROM accounts WHERE account_id = NEW.account_id
                ) THEN RAISE(ABORT, 'DAILY_LIMIT') END;
            END;

            CREATE TRIGGER txn_status_audit_trigger
            AFTER UPDATE OF status ON transactions
            FOR EACH ROW
            WHEN OLD.status IS NOT NEW.status
                 AND NOT (OLD.status = 'Pending' AND NEW.status = 'Approved')
            BEGIN
                INSERT INTO audit_log (
                    transaction_id, event_type, old_status, new_status, notes, created_at
                ) VALUES (
                    NEW.id, 'STATUS_CHANGE', OLD.status, NEW.status, NULL,
                    strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                );
            END;
        """)
        self.db.commit()

    def _seed_accounts(self):
        now = _now_iso()
        rows = [
            ("ACC10294", "Nik Kumar", "Active", 500000.00),
            ("ACC20381", "Priya Singh", "Active", 250000.00),
            ("ACC30019", "Raj Verma", "Suspended", 100000.00),
            ("ACC40772", "Anita Joshi", "Active", 1000000.00),
        ]
        self.db.executemany("""
            INSERT OR IGNORE INTO accounts (
                account_id, owner_name, full_name, status, daily_limit, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
        """, [(a, n, n, s, limit, now) for a, n, s, limit in rows])
        self.db.commit()

    def _audit(self, transaction_id, event_type, old_status=None,
               new_status=None, notes=None):
        self.db.execute("""
            INSERT INTO audit_log (
                transaction_id, event_type, old_status, new_status, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
        """, (transaction_id, event_type, old_status, new_status, notes, _now_iso()))
        self.db.commit()

    def _trigger_notes(self, code, account_id, amount):
        account = self.db.execute(
            "SELECT status, daily_limit FROM accounts WHERE account_id = ?", (account_id,)
        ).fetchone()
        if code == "ACCOUNT_NOT_FOUND":
            return f"Account not found: {account_id}"
        if code == "ACCOUNT_RESTRICTED":
            return f"Account status: {account['status']}"
        if code == "SINGLE_TRANSACTION_LIMIT":
            return f"Amount {amount:.2f} exceeds limit {account['daily_limit']:.2f}"
        if code == "DAILY_LIMIT":
            spent = self.db.execute("""
                SELECT COALESCE(SUM(amount), 0) FROM transactions
                WHERE account_id = ?
                  AND status IN ('Approved', 'Awaiting Verification', 'Verified')
                  AND date(created_at) = date('now')
            """, (account_id,)).fetchone()[0]
            return f"Daily limit exceeded. Spent today: {spent:.2f}"
        return code

    def create_transaction(self, account_id, amount, lat, lon):
        transaction_id = str(uuid.uuid4())
        created_at = _now_iso()
        values = (transaction_id, account_id, amount, "Pending", 0, 0.0,
                  lat, lon, created_at)
        try:
            self.db.execute("""
                INSERT INTO transactions (
                    id, account_id, amount, status, is_fraudulent, risk_score,
                    latitude, longitude, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, values)
            # PostgreSQL's trigger changes Pending to Approved. SQLite cannot assign NEW,
            # so do the equivalent update after its BEFORE trigger accepts the insert.
            self.db.execute(
                "UPDATE transactions SET status = 'Approved' WHERE id = ?",
                (transaction_id,),
            )
            self.db.commit()
            return self.get_transaction(transaction_id)
        except sqlite3.IntegrityError as exc:
            self.db.rollback()
            code = str(exc)
            notes = self._trigger_notes(code, account_id, amount)

            # A declined attempt remains visible in the ledger, as in the PostgreSQL flow.
            if code != "ACCOUNT_NOT_FOUND":
                self.db.execute("""
                    INSERT INTO transactions (
                        id, account_id, amount, status, is_fraudulent, risk_score,
                        latitude, longitude, created_at
                    ) VALUES (?, ?, ?, 'Declined', 0, 0.0, ?, ?, ?)
                """, (transaction_id, account_id, amount, lat, lon, created_at))
                self._audit(
                    transaction_id, "TRIGGER_DECLINE", "Pending", "Declined", notes
                )
                transaction = self.get_transaction(transaction_id)
            else:
                transaction = {
                    "id": transaction_id,
                    "account_id": account_id,
                    "amount": amount,
                    "status": "Declined",
                    "is_fraudulent": False,
                    "risk_score": 0.0,
                    "latitude": lat,
                    "longitude": lon,
                    "created_at": created_at,
                }
            transaction["trigger_reason"] = notes
            raise TriggerDecline(transaction) from exc

    def get_transaction(self, transaction_id):
        row = self.db.execute(
            "SELECT * FROM transactions WHERE id = ?", (transaction_id,)
        ).fetchone()
        return dict(row) if row else None

    def find_pending(self, account_id):
        row = self.db.execute("""
            SELECT * FROM transactions
            WHERE account_id = ? AND status = 'Awaiting Verification'
            ORDER BY created_at DESC LIMIT 1
        """, (account_id,)).fetchone()
        return dict(row) if row else None

    def update_transaction_status(self, transaction_id, status,
                                  is_fraudulent=False, risk_score=0.0):
        self.db.execute("""
            UPDATE transactions
            SET status = ?, is_fraudulent = ?, risk_score = ?
            WHERE id = ?
        """, (status, int(is_fraudulent), risk_score, transaction_id))
        self.db.commit()

    def record_event(self, transaction_id, event_type, old_status=None,
                     new_status=None, notes=None):
        self._audit(transaction_id, event_type, old_status, new_status, notes)

    def ledger_summary(self):
        row = self.db.execute("""
            SELECT
                COUNT(*) AS total_transactions,
                COALESCE(SUM(amount), 0) AS total_volume,
                SUM(CASE WHEN is_fraudulent = 1 THEN 1 ELSE 0 END) AS fraud_count,
                SUM(CASE WHEN status = 'Approved' THEN 1 ELSE 0 END) AS approved,
                SUM(CASE WHEN status = 'Declined' THEN 1 ELSE 0 END) AS declined,
                SUM(CASE WHEN status = 'Awaiting Verification' THEN 1 ELSE 0 END) AS awaiting,
                SUM(CASE WHEN datetime(created_at) >= datetime('now', '-1 minute') THEN 1 ELSE 0 END)
                    / 60.0 AS throughput
            FROM transactions
        """).fetchone()
        result = dict(row)
        result["total_volume"] = float(result["total_volume"] or 0)
        for key in ("total_transactions", "fraud_count", "approved", "declined", "awaiting"):
            result[key] = int(result[key] or 0)
        result["throughput"] = round(float(result["throughput"] or 0), 2)
        result["fraud_rate"] = round(
            100.0 * result["fraud_count"] / result["total_transactions"], 2
        ) if result["total_transactions"] else 0.0
        result["status_breakdown"] = {
            "Approved": result["approved"],
            "Declined": result["declined"],
            "Awaiting Verification": result["awaiting"],
        }
        result["transactions"] = self.recent_transactions(50)
        return result

    def recent_transactions(self, limit=50):
        rows = self.db.execute("""
            SELECT id, account_id, amount, status, is_fraudulent, risk_score,
                   latitude, longitude, created_at
            FROM transactions ORDER BY created_at DESC LIMIT ?
        """, (max(1, min(int(limit), 500)),)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["amount"] = float(item["amount"])
            item["risk_score"] = float(item["risk_score"] or 0)
            item["is_fraudulent"] = bool(item["is_fraudulent"])
            result.append(item)
        return result

    def list_accounts(self, search=None):
        if search:
            pattern = f"%{search}%"
            rows = self.db.execute("""
                SELECT account_id, owner_name, full_name, email, phone,
                       kyc_document, status, daily_limit, created_at
                FROM accounts
                WHERE account_id LIKE ? OR COALESCE(full_name, owner_name) LIKE ?
                ORDER BY account_id DESC
            """, (pattern, pattern)).fetchall()
        else:
            rows = self.db.execute("""
                SELECT account_id, owner_name, full_name, email, phone,
                       kyc_document, status, daily_limit, created_at
                FROM accounts ORDER BY account_id DESC
            """).fetchall()
        return [dict(row) for row in rows]

    def create_account(self, account_id, full_name, email, phone, kyc_document):
        self.db.execute("""
            INSERT OR IGNORE INTO accounts (
                account_id, owner_name, full_name, email, phone, kyc_document,
                status, daily_limit, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'Active', 500000.00, ?)
        """, (account_id, full_name, full_name, email, phone, kyc_document, _now_iso()))
        self.db.commit()

    def audit_log(self, limit=50):
        rows = self.db.execute("""
            SELECT id, transaction_id, event_type, old_status, new_status,
                   notes, created_at
            FROM audit_log ORDER BY created_at DESC, id DESC LIMIT ?
        """, (max(1, min(int(limit), 200)),)).fetchall()
        return [dict(row) for row in rows]


ledger = Ledger()

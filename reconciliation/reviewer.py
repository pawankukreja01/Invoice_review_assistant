"""Local, append-only reviewer decisions, stored separately from predictions."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3


ACTION_LABELS = {
    "confirm_match": "Confirm match",
    "dismiss_flag": "Dismiss flag",
    "request_evidence": "Request evidence",
}
RESOLVED_STATUSES = frozenset({"Confirmed", "Dismissed"})


@dataclass(frozen=True)
class ReviewDecision:
    case_id: str
    action: str
    payment_id: str | None
    invoice_id: str | None
    recorded_at: str


def review_status(payment_ids: tuple[str, ...], decisions: list[ReviewDecision]) -> str:
    if not decisions:
        return "Awaiting review"
    if decisions[-1].action == "dismiss_flag":
        return "Dismissed"
    confirmed = {decision.payment_id for decision in decisions if decision.action == "confirm_match"}
    if set(payment_ids) <= confirmed:
        return "Confirmed"
    if decisions[-1].action == "request_evidence":
        return "Evidence requested"
    return "Partially confirmed"


class DecisionStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)

        with closing(sqlite3.connect(self.path)) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS review_decisions (
                    event_id INTEGER PRIMARY KEY,
                    dataset_key TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    action TEXT NOT NULL CHECK (
                        action IN ('confirm_match', 'dismiss_flag', 'request_evidence')
                    ),
                    payment_id TEXT,
                    invoice_id TEXT,
                    recorded_at TEXT NOT NULL,
                    CHECK (
                        (action = 'confirm_match' AND payment_id IS NOT NULL AND invoice_id IS NOT NULL)
                        OR (action <> 'confirm_match' AND payment_id IS NULL AND invoice_id IS NULL)
                    )
                );
                CREATE INDEX IF NOT EXISTS decisions_by_dataset
                    ON review_decisions (dataset_key, event_id);
                CREATE UNIQUE INDEX IF NOT EXISTS confirmed_payment
                    ON review_decisions (dataset_key, payment_id) WHERE action = 'confirm_match';
                CREATE UNIQUE INDEX IF NOT EXISTS confirmed_invoice
                    ON review_decisions (dataset_key, invoice_id) WHERE action = 'confirm_match';
                """
            )
            yield connection

    def decisions(self, dataset_key: str) -> dict[str, list[ReviewDecision]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT case_id, action, payment_id, invoice_id, recorded_at
                FROM review_decisions WHERE dataset_key = ? ORDER BY event_id
                """,
                (dataset_key,),
            )
            grouped: dict[str, list[ReviewDecision]] = {}
            for row in rows:
                decision = ReviewDecision(*row)
                grouped.setdefault(decision.case_id, []).append(decision)
        return grouped

    def record(
        self,
        dataset_key: str,
        case_id: str,
        action: str,
        *,
        payment_id: str | None = None,
        invoice_id: str | None = None,
    ) -> ReviewDecision:
        if not dataset_key or not case_id or action not in ACTION_LABELS:
            raise ValueError("Enter a valid case and review action.")
        if action == "confirm_match" and (not payment_id or not invoice_id):
            raise ValueError("A confirmation requires a payment and an invoice.")
        if action != "confirm_match" and (payment_id is not None or invoice_id is not None):
            raise ValueError("Only a confirmation can include payment and invoice IDs.")

        recorded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            with self._connection() as connection, connection:
                connection.execute("BEGIN IMMEDIATE")
                dismissed = connection.execute(
                    """
                    SELECT 1 FROM review_decisions
                    WHERE dataset_key = ? AND case_id = ? AND action = 'dismiss_flag'
                    """,
                    (dataset_key, case_id),
                ).fetchone()
                if dismissed:
                    raise ValueError("This flag has already been dismissed.")
                connection.execute(
                    """
                    INSERT INTO review_decisions
                        (dataset_key, case_id, action, payment_id, invoice_id, recorded_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (dataset_key, case_id, action, payment_id, invoice_id, recorded_at),
                )
        except sqlite3.IntegrityError as error:
            raise ValueError("This payment or invoice has already been confirmed in this run.") from error
        return ReviewDecision(case_id, action, payment_id, invoice_id, recorded_at)

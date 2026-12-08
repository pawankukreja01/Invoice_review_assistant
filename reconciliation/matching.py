"""Normalize source records, retrieve candidate pairs, and resolve invoice claims."""

from __future__ import annotations

import hashlib
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd
from rapidfuzz import fuzz
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "amount_diff_minor",
    "supplier_similarity",
    "reference_similarity",
    "date_diff_days",
    "reference_exact",
    "reference_present",
]
PAIR_COLUMNS = ["payment_id", "invoice_id"]
CANDIDATE_COLUMNS = PAIR_COLUMNS + FEATURE_COLUMNS + ["retrieval_rank"]
REASON_LABELS = {
    "invoice_conflict": "Competing invoice claims",
    "amount_difference": "Amount differs from the invoice",
    "unmatched": "No plausible invoice found",
    "ambiguous": "Multiple plausible invoices",
    "reference_review": "Reference or supplier needs verification",
    "low_confidence": "Candidate evidence below the acceptance threshold",
}
REVIEW_PRIORITIES = {
    "invoice_conflict": 100,
    "amount_difference": 90,
    "unmatched": 80,
    "ambiguous": 70,
    "reference_review": 60,
    "low_confidence": 50,
}
SHORTLIST_LIMIT = 5
MIN_SUPPLIER_SIMILARITY = 60
MIN_SIMILARITY_WITH_EXACT_REFERENCE = 40
MAX_EARLY_DAYS = 14
MAX_LATE_DAYS = 120
SEARCH_DESCRIPTION = (
    "Searched the supplied invoices in the same currency. Included every exact "
    "normalized supplier and reference claim. For other candidates, searched from "
    f"{MAX_EARLY_DAYS} days before through {MAX_LATE_DAYS} days after the invoice date, "
    "within the greater of 100 minor units and 1% of the invoice amount, with "
    f"supplier similarity of at least {MIN_SUPPLIER_SIMILARITY}/100 "
    f"({MIN_SIMILARITY_WITH_EXACT_REFERENCE}/100 with an exact reference). "
    f"Kept at most {SHORTLIST_LIMIT} candidates per payment unless more exact claims existed."
)

# An exact reference claim precedes the amount filter. One underpaid or
# overpaid claimant can make a second otherwise exact claim unsafe.
REFERENCE_CLAIM_SQL = """
SELECT p.payment_id, i.invoice_id,
       p.amount_minor_norm = i.amount_minor_norm AS amount_exact
FROM payments p
JOIN invoices i ON p.currency_norm = i.currency_norm
               AND p.supplier_norm = i.supplier_norm
               AND p.reference_norm = i.reference_norm
WHERE p.reference_norm <> ''
ORDER BY p.payment_id, i.invoice_id
"""
EXACT_MATCH_SQL = """
WITH counted_claims AS (
    SELECT *,
           COUNT(*) OVER (PARTITION BY payment_id) AS invoice_claims,
           COUNT(*) OVER (PARTITION BY invoice_id) AS payment_claims
    FROM reference_claims
)
SELECT payment_id, invoice_id
FROM counted_claims
WHERE amount_exact AND invoice_claims = 1 AND payment_claims = 1
ORDER BY payment_id, invoice_id
"""
CANDIDATE_SQL = """
WITH comparisons AS (
    SELECT p.payment_id, i.invoice_id,
           p.supplier_norm AS payment_supplier, i.supplier_norm AS invoice_supplier,
           p.reference_norm AS payment_reference, i.reference_norm AS invoice_reference,
           ABS(p.amount_minor_norm - i.amount_minor_norm) AS amount_diff_minor,
           GREATEST(100, i.amount_minor_norm // 100) AS amount_tolerance,
           DATE_DIFF('day', i.date_norm, p.date_norm) AS signed_date_gap,
           p.reference_norm <> '' AND p.reference_norm = i.reference_norm AS reference_exact,
           p.supplier_norm = i.supplier_norm AS supplier_exact
    FROM payments p
    JOIN invoices i ON p.currency_norm = i.currency_norm
)
SELECT * FROM comparisons
WHERE (supplier_exact AND reference_exact)
   OR (amount_diff_minor <= amount_tolerance AND signed_date_gap BETWEEN ? AND ?)
"""


@dataclass(frozen=True)
class ReviewCase:
    case_id: str
    reason: str
    payment_ids: tuple[str, ...]
    invoice_ids: tuple[str, ...]
    priority: int
    search_description: str


@dataclass
class RunResult:
    accepted: dict[str, str]
    cases: list[ReviewCase]
    candidates: pd.DataFrame
    reference_claims: pd.DataFrame


def _fold_text(value: str) -> str:
    text = unicodedata.normalize("NFKD", value).casefold()
    return "".join(character for character in text if not unicodedata.combining(character))


def normalize_supplier(value: str) -> str:
    text = _fold_text(value).replace("&", " and ")
    words = "".join(character if character.isalnum() else " " for character in text)
    return " ".join(words.split())


def normalize_reference(value: str) -> str:
    return "".join(character for character in _fold_text(value) if character.isalnum())


def _normalize_source(frame: pd.DataFrame, kind: str) -> pd.DataFrame:
    id_column = f"{kind}_id"
    date_column = f"{kind}_date"
    reference_column = f"{kind}_reference"
    columns = [id_column, "supplier_name", reference_column, date_column, "currency", "amount_minor"]
    if sorted(frame.columns) != sorted(columns):
        raise ValueError(f"{kind} records must use these columns only: {', '.join(columns)}")

    result = frame.loc[:, columns].copy()
    source = result.astype("string")
    ids = source[id_column]
    if not ids.str.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", na=False).all():
        raise ValueError(f"{id_column} must contain 1–80 letters, digits, dots, hyphens or underscores")
    if ids.duplicated().any():
        raise ValueError(f"{id_column} must be unique")
    result[id_column] = ids

    raw_dates = source[date_column].str.strip()
    dates = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
    if not raw_dates.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", na=False).all() or dates.isna().any():
        raise ValueError(f"{date_column} must contain valid ISO dates (YYYY-MM-DD)")
    result["date_norm"] = dates

    result["supplier_norm"] = source["supplier_name"].fillna("").map(normalize_supplier).astype("string")
    if result["supplier_norm"].eq("").any():
        raise ValueError(f"{kind} supplier_name must contain a letter or digit")
    result["reference_norm"] = source[reference_column].fillna("").map(normalize_reference).astype("string")

    currency = source["currency"].str.strip().str.upper()
    if not currency.str.fullmatch(r"[A-Z]{3}", na=False).all():
        raise ValueError(f"{kind} currency must be a three-letter currency code")
    result["currency_norm"] = currency

    amounts = source["amount_minor"].str.strip()
    if not amounts.str.fullmatch(r"[0-9]{1,12}", na=False).all():
        raise ValueError(f"{kind} amount_minor must be a positive integer of up to 12 digits")
    amounts_minor = amounts.astype("int64")
    if amounts_minor.le(0).any():
        raise ValueError(f"{kind} amount_minor must be positive")
    result["amount_minor_norm"] = amounts_minor
    return result


def normalize_records(invoices: pd.DataFrame, payments: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preserve incoming values and add explicitly typed comparison columns."""
    return _normalize_source(invoices, "invoice"), _normalize_source(payments, "payment")


def read_records(
    invoice_path: str | Path, payment_path: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load two source CSVs while retaining string form, including leading zeros."""
    csv_options = {"dtype": str, "keep_default_na": False, "encoding": "utf-8-sig", "engine": "python"}
    invoices = pd.read_csv(invoice_path, **csv_options)
    payments = pd.read_csv(payment_path, **csv_options)
    if not isinstance(invoices.index, pd.RangeIndex) or not isinstance(payments.index, pd.RangeIndex):
        raise ValueError("Each source CSV row must have the same number of fields as its header")
    return normalize_records(invoices, payments)


def shortlist(invoices: pd.DataFrame, payments: pd.DataFrame) -> pd.DataFrame:
    """Retrieve independently of the answer key and add interpretable pair features."""
    with duckdb.connect(config={"enable_external_access": "false"}) as connection:
        connection.register("invoices", invoices)
        connection.register("payments", payments)
        comparisons = connection.execute(CANDIDATE_SQL, [-MAX_EARLY_DAYS, MAX_LATE_DAYS]).fetchdf()

    rows = []
    for row in comparisons.itertuples(index=False):
        supplier_similarity = max(
            fuzz.ratio(row.payment_supplier, row.invoice_supplier),
            fuzz.token_sort_ratio(row.payment_supplier, row.invoice_supplier),
        )
        minimum_similarity = (
            MIN_SIMILARITY_WITH_EXACT_REFERENCE if row.reference_exact else MIN_SUPPLIER_SIMILARITY
        )
        if supplier_similarity < minimum_similarity:
            continue
        reference_present = bool(row.payment_reference and row.invoice_reference)
        reference_similarity = (
            fuzz.ratio(row.payment_reference, row.invoice_reference) if reference_present else 0.0
        )
        rows.append(
            {
                "payment_id": row.payment_id,
                "invoice_id": row.invoice_id,
                "amount_diff_minor": row.amount_diff_minor,
                "supplier_similarity": supplier_similarity,
                "reference_similarity": reference_similarity,
                "date_diff_days": abs(row.signed_date_gap),
                "reference_exact": int(row.reference_exact),
                "reference_present": int(reference_present),
                "reference_claim": row.reference_exact and row.supplier_exact,
            }
        )
    if not rows:
        return pd.DataFrame(columns=CANDIDATE_COLUMNS)
    ranked = pd.DataFrame.from_records(rows).sort_values(
        [
            "payment_id",
            "reference_claim",
            "reference_exact",
            "supplier_similarity",
            "reference_similarity",
            "amount_diff_minor",
            "date_diff_days",
            "invoice_id",
        ],
        ascending=[True, False, False, False, False, True, True, True],
    )
    ranked["retrieval_rank"] = ranked.groupby("payment_id", sort=False).cumcount() + 1
    keep = ranked["reference_claim"] | ranked["retrieval_rank"].le(SHORTLIST_LIMIT)
    return ranked.loc[keep, CANDIDATE_COLUMNS].reset_index(drop=True)


def _review_case(
    reason: str,
    payment_ids: tuple[str, ...],
    invoice_ids: set[str],
) -> ReviewCase:
    if len(payment_ids) == 1:
        case_id = f"review-payment-{payment_ids[0]}"
    else:
        signature = hashlib.sha256("\x00".join(payment_ids).encode()).hexdigest()[:24]
        case_id = f"review-conflict-{signature}"
    return ReviewCase(
        case_id=case_id,
        reason=reason,
        payment_ids=payment_ids,
        invoice_ids=tuple(sorted(invoice_ids)),
        priority=REVIEW_PRIORITIES[reason],
        search_description=SEARCH_DESCRIPTION,
    )


def _claim_conflicts(claims: list[tuple[str, str]]) -> list[tuple[tuple[str, ...], set[str]]]:
    payment_claims: dict[str, set[str]] = defaultdict(set)
    invoice_claims: dict[str, set[str]] = defaultdict(set)
    for payment_id, invoice_id in claims:
        payment_claims[payment_id].add(invoice_id)
        invoice_claims[invoice_id].add(payment_id)

    conflicts = []
    examined = set()
    for payment_id, invoice_ids in payment_claims.items():
        if payment_id in examined:
            continue
        if len(invoice_ids) == 1 and len(invoice_claims[next(iter(invoice_ids))]) == 1:
            continue
        component_payments = {payment_id}
        component_invoices = set()
        to_visit = [payment_id]
        while to_visit:
            current = to_visit.pop()
            new_invoices = payment_claims[current] - component_invoices
            component_invoices.update(new_invoices)
            for invoice_id in new_invoices:
                new_payments = invoice_claims[invoice_id] - component_payments
                component_payments.update(new_payments)
                to_visit.extend(new_payments)
        examined.update(component_payments)
        conflicts.append((tuple(sorted(component_payments)), component_invoices))
    return conflicts


def _assemble_result(
    payments: pd.DataFrame,
    candidates: pd.DataFrame,
    reference_claims: pd.DataFrame,
    proposed: dict[str, str],
    reasons: dict[str, str],
) -> RunResult:
    claims = list(reference_claims[PAIR_COLUMNS].itertuples(index=False, name=None))
    claims.extend(proposed.items())
    candidates_by_payment = {
        payment_id: set(group["invoice_id"])
        for payment_id, group in candidates.groupby("payment_id", sort=False)
    }
    claims_by_payment: dict[str, set[str]] = defaultdict(set)
    for payment_id, invoice_id in claims:
        claims_by_payment[payment_id].add(invoice_id)

    cases = []
    conflicted = set()
    for payment_ids, invoice_ids in _claim_conflicts(claims):
        for payment_id in payment_ids:
            invoice_ids.update(candidates_by_payment.get(payment_id, set()))
        cases.append(_review_case("invoice_conflict", payment_ids, invoice_ids))
        conflicted.update(payment_ids)

    accepted = {payment_id: invoice_id for payment_id, invoice_id in proposed.items() if payment_id not in conflicted}
    for payment_id in payments["payment_id"]:
        if payment_id in accepted or payment_id in conflicted:
            continue
        invoice_ids = claims_by_payment[payment_id] | candidates_by_payment.get(payment_id, set())
        reason = reasons.get(payment_id, "reference_review" if invoice_ids else "unmatched")
        cases.append(_review_case(reason, (payment_id,), invoice_ids))

    cases.sort(key=lambda case: (-case.priority, case.case_id))
    return RunResult(accepted, cases, candidates, reference_claims)


def exact_match(
    invoices: pd.DataFrame, payments: pd.DataFrame, candidates: pd.DataFrame | None = None
) -> RunResult:
    """Auto-match only pairs with equal amounts and a unique claim in both directions."""
    if candidates is None:
        candidates = shortlist(invoices, payments)
    with duckdb.connect(config={"enable_external_access": "false"}) as connection:
        connection.register("invoices", invoices)
        connection.register("payments", payments)
        reference_claims = connection.execute(REFERENCE_CLAIM_SQL).fetchdf()
        connection.register("reference_claims", reference_claims)
        proposed = dict(connection.execute(EXACT_MATCH_SQL).fetchall())

    reasons = {
        row.payment_id: "amount_difference"
        for row in reference_claims.itertuples(index=False)
        if not row.amount_exact
    }
    return _assemble_result(payments, candidates, reference_claims, proposed, reasons)


def fit_model(candidates: pd.DataFrame, truth_links: dict[str, str | None]) -> Pipeline:
    """Fit from a training shortlist. Truth is used only to construct labels."""
    labels = candidates["payment_id"].map(truth_links).eq(candidates["invoice_id"]).astype(int)
    if labels.nunique() != 2:
        raise ValueError("Training candidates must include both true links and negative comparisons")
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(random_state=42, max_iter=1_000)),
        ]
    )
    return model.fit(candidates[FEATURE_COLUMNS], labels)


def score_candidates(candidates: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    """Score and rank pairs once so acceptance thresholds can be tested independently."""
    scored = candidates.copy()
    scored["score"] = (
        model.predict_proba(scored[FEATURE_COLUMNS])[:, 1] if len(scored) else pd.Series(dtype=float)
    )
    scored = scored.sort_values(["payment_id", "score", "invoice_id"], ascending=[True, False, True])
    scored["rank"] = scored.groupby("payment_id", sort=False).cumcount() + 1
    return scored.reset_index(drop=True)


def model_match(
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    candidates: pd.DataFrame,
    model: Pipeline | None = None,
    min_score: float = 0.9,
    min_margin: float = 0.2,
    *,
    baseline: RunResult | None = None,
) -> RunResult:
    """Retain exact rules, apply model gates, then check contention across all claims."""
    if not 0 <= min_score <= 1 or not 0 <= min_margin <= 1:
        raise ValueError("Acceptance score and margin must be between 0 and 1")
    if model is not None:
        candidates = score_candidates(candidates, model)
    if "rank" not in candidates.columns or "score" not in candidates.columns:
        raise ValueError("Provide a fitted model or an already scored shortlist")
    if baseline is None:
        baseline = exact_match(invoices, payments, candidates)

    reference_claims = baseline.reference_claims
    reference_payments = set(reference_claims["payment_id"])
    proposed = baseline.accepted.copy()
    reasons = {
        row.payment_id: "amount_difference"
        for row in reference_claims.itertuples(index=False)
        if not row.amount_exact
    }
    for payment_id, group in candidates.groupby("payment_id", sort=False):
        if payment_id in reference_payments:
            continue
        leading = group.nsmallest(2, "rank")
        top = leading.iloc[0]
        # A lone candidate is governed by the score gate. When a runner-up
        # exists, a score tie is ambiguous even with a configured zero margin.
        margin = float(top["score"] - leading.iloc[1]["score"]) if len(leading) == 2 else 1.0
        if top["amount_diff_minor"]:
            reasons[payment_id] = "amount_difference"
        elif top["score"] < min_score:
            reasons[payment_id] = "low_confidence"
        elif margin <= 1e-12 or margin < min_margin:
            reasons[payment_id] = "ambiguous"
        else:
            proposed[payment_id] = top["invoice_id"]
    return _assemble_result(payments, candidates, reference_claims, proposed, reasons)

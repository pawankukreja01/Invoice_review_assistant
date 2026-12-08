from pathlib import Path

import pandas as pd
import pytest

from reconciliation.matching import (
    FEATURE_COLUMNS,
    exact_match,
    fit_model,
    model_match,
    normalize_records,
    read_records,
    score_candidates,
    shortlist,
)


def source_records(invoice_rows, payment_rows):
    invoices = pd.DataFrame(
        invoice_rows,
        columns=["invoice_id", "supplier_name", "invoice_reference", "invoice_date", "currency", "amount_minor"],
    )
    payments = pd.DataFrame(
        payment_rows,
        columns=["payment_id", "supplier_name", "payment_reference", "payment_date", "currency", "amount_minor"],
    )
    return normalize_records(invoices, payments)


def test_normalization_preserves_source_values_and_exact_pence():
    invoices, payments = source_records(
        [("INV-A", "  Café & Sons, Ltd.  ", " Inv / 030 ", "2026-01-02", " gbp ", "004800")],
        [("PAY-A", "Cafe and Sons Ltd", "inv030", "2026-01-12", "GBP", "4800")],
    )

    row = invoices.iloc[0]
    assert row["supplier_name"] == "  Café & Sons, Ltd.  "
    assert row["invoice_reference"] == " Inv / 030 "
    assert row["amount_minor"] == "004800"
    assert row["supplier_norm"] == "cafe and sons ltd"
    assert row["reference_norm"] == "inv030"
    assert row["amount_minor_norm"] == 4800
    assert row["currency_norm"] == "GBP"
    assert exact_match(invoices, payments).accepted == {"PAY-A": "INV-A"}


def test_normalization_rejects_noninteger_minor_units():
    with pytest.raises(ValueError, match="positive integer"):
        source_records(
            [("INV-A", "Example Services", "A", "2026-01-02", "GBP", "4800.01")],
            [],
        )


@pytest.fixture
def recurring_and_duplicate():
    return source_records(
        [
            ("INV-1042", "Greystone Facilities", "INV-1042", "2026-01-10", "GBP", "480000"),
            ("INV-1088", "Greystone Facilities", "INV-1088", "2026-01-17", "GBP", "480000"),
            ("INV-2031", "Broadgate Facilities", "INV-2031", "2026-01-10", "GBP", "480000"),
            ("INV-2067", "Broadgate Facilities", "INV-2067", "2026-01-17", "GBP", "480000"),
        ],
        [
            ("PAY-31", "Greystone Facilities", "INV-1042", "2026-01-20", "GBP", "480000"),
            ("PAY-44", "Greystone Facilities", "INV-1042", "2026-01-22", "GBP", "480000"),
            ("PAY-71", "Broadgate Facilities", "INV-2031", "2026-01-20", "GBP", "480000"),
            ("PAY-74", "Broadgate Facilities", "INV-2067", "2026-01-22", "GBP", "480000"),
        ],
    )


def test_exact_baseline_groups_duplicate_claims_and_accepts_recurring_payments(recurring_and_duplicate):
    result = exact_match(*recurring_and_duplicate)

    assert result.accepted == {"PAY-71": "INV-2031", "PAY-74": "INV-2067"}
    assert len(result.cases) == 1
    case = result.cases[0]
    assert case.reason == "invoice_conflict"
    assert case.payment_ids == ("PAY-31", "PAY-44")
    assert {"INV-1042", "INV-1088"}.issubset(case.invoice_ids)


def test_an_amount_mismatch_still_blocks_competing_exact_invoice_claim():
    invoices, payments = source_records(
        [("INV-4", "Greystone Facilities", "INV-4", "2026-01-10", "GBP", "480000")],
        [
            ("PAY-1", "Greystone Facilities", "INV-4", "2026-01-20", "GBP", "480000"),
            ("PAY-2", "Greystone Facilities", "INV-4", "2026-01-22", "GBP", "900000"),
        ],
    )

    result = exact_match(invoices, payments)
    assert result.accepted == {}
    assert result.cases[0].reason == "invoice_conflict"
    assert result.cases[0].payment_ids == ("PAY-1", "PAY-2")


def test_candidate_features_are_independent_of_training_truth(recurring_and_duplicate):
    candidates = shortlist(*recurring_and_duplicate)
    truth = {
        "PAY-31": "INV-1042",
        "PAY-44": "INV-1088",
        "PAY-71": "INV-2031",
        "PAY-74": "INV-2067",
    }
    model = fit_model(candidates.assign(simulated_truth="injected extra metadata"), truth)
    scored = score_candidates(candidates, model)

    assert list(model.feature_names_in_) == FEATURE_COLUMNS
    assert scored["score"].between(0, 1).all()
    assert set(scored["payment_id"]) == set(truth)


def test_blank_reference_does_not_exact_match_and_model_checks_invoice_contention():
    invoices, payments = source_records(
        [("INV-A", "Example Services", "", "2026-01-10", "GBP", "480000")],
        [
            ("PAY-A", "Example Services", "", "2026-01-20", "GBP", "480000"),
            ("PAY-B", "Example Services", "", "2026-01-20", "GBP", "480000"),
        ],
    )
    candidates = shortlist(invoices, payments)
    baseline = exact_match(invoices, payments, candidates)
    assert baseline.accepted == {}
    assert all(case.reason == "reference_review" for case in baseline.cases)

    scored = candidates.assign(score=0.99, rank=1)
    result = model_match(invoices, payments, scored, baseline=baseline)

    assert result.accepted == {}
    assert len(result.cases) == 1
    assert result.cases[0].reason == "invoice_conflict"
    assert result.cases[0].payment_ids == ("PAY-A", "PAY-B")


def test_score_ties_remain_ambiguous_with_a_zero_margin():
    invoices, payments = source_records(
        [
            ("INV-A", "Example Services", "A", "2026-01-10", "GBP", "480000"),
            ("INV-B", "Example Services", "B", "2026-01-10", "GBP", "480000"),
        ],
        [("PAY-A", "Example Services", "", "2026-01-20", "GBP", "480000")],
    )
    scored = shortlist(invoices, payments).assign(score=0.99, rank=[1, 2])

    result = model_match(invoices, payments, scored, min_margin=0)

    assert result.accepted == {}
    assert result.cases[0].reason == "ambiguous"
    assert result.cases[0].invoice_ids == ("INV-A", "INV-B")


def test_empty_invoice_file_is_an_unmatched_result():
    invoices, payments = source_records(
        [],
        [("PAY-A", "Example Services", "", "2026-01-20", "GBP", "480000")],
    )

    result = exact_match(invoices, payments)

    assert result.accepted == {}
    assert result.candidates.empty
    assert result.cases[0].reason == "unmatched"


def test_public_demo_covers_all_five_expected_outcomes():
    demo = Path(__file__).resolve().parents[1] / "data" / "demo"
    invoices, payments = read_records(demo / "invoices.csv", demo / "payments.csv")

    result = exact_match(invoices, payments)

    assert result.accepted == {
        "PAY-10": "INV-1010",
        "PAY-51": "INV-1151",
        "PAY-52": "INV-1152",
    }
    cases = {case.payment_ids: case for case in result.cases}
    assert cases[("PAY-20",)].reason == "reference_review"
    conflict = cases[("PAY-31", "PAY-44")]
    assert conflict.reason == "invoice_conflict"
    assert conflict.invoice_ids == ("INV-1042", "INV-1088")
    assert cases[("PAY-60",)].reason == "unmatched"

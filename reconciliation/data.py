"""Deterministic synthetic sources and separately generated evaluation labels."""

from __future__ import annotations

import csv
import json
import random
from datetime import date, timedelta
from pathlib import Path

DEFAULT_SEED = 84321
DEFAULT_GROUPS = 72
SOURCE_FILES = ("invoices.csv", "payments.csv")
INVOICE_COLUMNS = (
    "invoice_id", "supplier_name", "invoice_reference", "invoice_date", "currency", "amount_minor"
)
PAYMENT_COLUMNS = (
    "payment_id", "supplier_name", "payment_reference", "payment_date", "currency", "amount_minor"
)
COHORT_COLUMNS = ("record_id", "record_type", "group_id", "partition")

_PLACES = (
    "Alderwick", "Bramblemere", "Cresswell", "Dovemarch", "Elmbank", "Fairwick",
    "Grafton", "Heronford", "Irondale", "Juniperfield", "Kestrelmoor", "Larchgate",
)
_TRADES = ("Print", "Facilities", "Packaging", "Lighting", "Catering", "Surveying")


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def generate_dataset(output_dir: Path, seed: int = DEFAULT_SEED, groups: int = DEFAULT_GROUPS) -> dict:
    """Write source CSVs, a supplier-group split manifest and a separate truth file."""
    if not 12 <= groups <= len(_PLACES) * len(_TRADES):
        raise ValueError("Supplier group count must be between 12 and 72.")
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    group_order = list(range(groups))
    random.Random(seed ^ 0x37A1).shuffle(group_order)
    validation_start = groups * 3 // 5
    test_start = groups * 4 // 5
    partitions = {
        group: "train" if rank < validation_start else "validation" if rank < test_start else "test"
        for rank, group in enumerate(group_order)
    }
    invoices, payments, cohorts, truth = [], [], [], []

    for group in range(groups):
        place = _PLACES[group // len(_TRADES)]
        trade = _TRADES[group % len(_TRADES)]
        supplier = f"{place} {trade} Services Ltd"
        alias = f"{place} {trade}"
        group_id = f"G-{group + 1:03d}"
        partition = partitions[group]
        invoice_rows = []
        origin = date(2025, 1, 1) + timedelta(days=rng.randint(0, 100))
        amounts = [rng.randrange(21_300, 725_900, 25) for _ in range(10)]
        amounts[3] = amounts[4] = 480_000
        amounts[6] = amounts[5]
        if group % 4 == 0:
            amounts[9] = amounts[7]
        for slot, amount in enumerate(amounts):
            invoice_id = f"INV-{group + 1:03d}{slot + 10:02d}"
            posted = origin + timedelta(days=slot * 14 + rng.randint(0, 2))
            invoice = {
                "invoice_id": invoice_id,
                "supplier_name": supplier,
                "invoice_reference": invoice_id,
                "invoice_date": posted.isoformat(),
                "currency": "GBP",
                "amount_minor": amount,
            }
            invoices.append(invoice)
            invoice_rows.append(invoice)
            cohorts.append(dict(record_id=invoice_id, record_type="invoice", group_id=group_id, partition=partition))

        for slot, invoice in enumerate(invoice_rows[:9]):
            payment_id = f"PAY-{group + 1:03d}{slot + 10:02d}"
            invoice_id = invoice["invoice_id"]
            reference = invoice["invoice_reference"]
            counterparty = supplier
            delay = rng.randint(19, 37)
            event = "ordinary"
            discrepancy_id = ""
            review_required = False
            if slot == 1:
                counterparty = "  " + supplier.lower() + "  "
                reference = reference.lower().replace("-", " ")
            elif slot == 2:
                reference = reference[:-2] + "82"
                counterparty = alias if group % 3 == 1 else supplier
                event = "reference_typo"
            elif slot in (5, 6) and group % 2 == 0:
                reference = invoice_rows[5]["invoice_reference"]
                event = "possible_duplicate"
                discrepancy_id = f"D-{group + 1:03d}-CLAIM"
                review_required = True
                if slot == 6 and group % 4 == 0:
                    invoice_id = invoice_rows[5]["invoice_id"]
            elif slot == 6:
                counterparty = alias
                event = "supplier_alias"
            elif slot == 7:
                event = "missing_reference"
                reference = ""
                if group % 4 == 0:
                    discrepancy_id = f"D-{group + 1:03d}-AMBIG"
                    review_required = True
            elif slot == 8 and group % 3 == 0:
                reference = ""
                counterparty = alias
                delay = 390 + rng.randint(0, 50)
                event = "outside_date_window"
                discrepancy_id = f"D-{group + 1:03d}-LATE"
                review_required = True
            elif slot == 8 and group % 3 == 1:
                counterparty = alias
                event = "supplier_alias"
            payment = {
                "payment_id": payment_id,
                "supplier_name": counterparty,
                "payment_reference": reference,
                "payment_date": (date.fromisoformat(invoice["invoice_date"]) + timedelta(days=delay)).isoformat(),
                "currency": "GBP",
                "amount_minor": invoice["amount_minor"],
            }
            payments.append(payment)
            cohorts.append(dict(record_id=payment_id, record_type="payment", group_id=group_id, partition=partition))
            truth.append({
                "payment_id": payment_id,
                "true_invoice_id": invoice_id,
                "event": event,
                "discrepancy_id": discrepancy_id,
                "expected_action": "review" if review_required else "match_if_supported",
            })
        if group % 3 != 1:
            payment_id = f"PAY-{group + 1:03d}99"
            payments.append({
                "payment_id": payment_id,
                "supplier_name": f"{place} {trade} Standalone Expense Service",
                "payment_reference": f"OTHER-{group + 1:03d}",
                "payment_date": (origin + timedelta(days=77)).isoformat(),
                "currency": "GBP",
                "amount_minor": 1_000_000 + group * 345,
            })
            cohorts.append(dict(record_id=payment_id, record_type="payment", group_id=group_id, partition=partition))
            truth.append({
                "payment_id": payment_id,
                "true_invoice_id": None,
                "event": "missing_invoice",
                "discrepancy_id": f"D-{group + 1:03d}-MISSING",
                "expected_action": "review",
            })

    _write_csv(output_dir / SOURCE_FILES[0], INVOICE_COLUMNS, invoices)
    _write_csv(output_dir / SOURCE_FILES[1], PAYMENT_COLUMNS, payments)
    _write_csv(output_dir / "cohorts.csv", COHORT_COLUMNS, cohorts)
    metadata = {"seed": seed, "supplier_groups": groups, "invoice_count": len(invoices), "payment_count": len(payments)}
    (output_dir / "answer_key.json").write_text(
        json.dumps({"generation": metadata, "payments": truth}, indent=2) + "\n", encoding="utf-8"
    )
    return metadata

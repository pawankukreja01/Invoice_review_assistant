"""Grouped training, held-out metrics, and safe local artifacts."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import json

import duckdb
import pandas as pd

from .data import SOURCE_FILES
from .matching import (
    FEATURE_COLUMNS, REASON_LABELS, ReviewCase, RunResult, exact_match, fit_model, model_match,
    read_records, score_candidates, shortlist,
)

DEFAULT_DATA = Path(".local/generated")
DEFAULT_ARTIFACTS = Path(".local/results")
DEMO_DATA = Path("data/demo")
ARTIFACT_VERSION = 1
PARTITIONS = ("train", "validation", "test")
SCORE_GRID = (0.55, 0.70, 0.80, 0.90, 0.95, 0.98, 1.0)
MARGIN_GRID = (0.04, 0.10, 0.20, 0.35)


def read_sources(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    return read_records(*(data_dir / name for name in SOURCE_FILES))


def load_partitions(data_dir: Path, invoices: pd.DataFrame, payments: pd.DataFrame) -> dict:
    """Validate complete, disjoint record and supplier groups before slicing sources."""
    manifest = pd.read_csv(data_dir / "cohorts.csv", dtype=str, keep_default_na=False)
    if set(manifest.columns) != {"record_id", "record_type", "group_id", "partition"}:
        raise ValueError("Invalid split manifest columns.")
    if (
        set(manifest["partition"]) != set(PARTITIONS)
        or set(manifest["record_type"]) != {"invoice", "payment"}
        or manifest["record_id"].duplicated().any()
        or (manifest["group_id"] == "").any()
        or (manifest.groupby("group_id")["partition"].nunique() != 1).any()
    ):
        raise ValueError("Split manifest has overlapping, missing or invalid groups.")
    source_sets = {
        "invoice": set(invoices["invoice_id"]), "payment": set(payments["payment_id"]),
    }
    for record_type, ids in source_sets.items():
        if set(manifest.loc[manifest["record_type"] == record_type, "record_id"]) != ids:
            raise ValueError(f"Split manifest must contain every {record_type} exactly once.")
    suppliers = pd.concat([
        invoices[["invoice_id", "supplier_norm"]].rename(columns={"invoice_id": "record_id"}),
        payments[["payment_id", "supplier_norm"]].rename(columns={"payment_id": "record_id"}),
    ])
    if (suppliers.merge(manifest).groupby("supplier_norm")["partition"].nunique() != 1).any():
        raise ValueError("A normalized supplier occurs in multiple partitions.")
    result = {}
    for partition in PARTITIONS:
        subset = manifest.loc[manifest["partition"] == partition]
        result[partition] = (
            invoices.loc[invoices["invoice_id"].isin(subset["record_id"])].copy(),
            payments.loc[payments["payment_id"].isin(subset["record_id"])].copy(),
        )
    return result


def _load_truth(data_dir: Path, partitions: dict) -> tuple[dict, pd.DataFrame]:
    payload = json.loads((data_dir / "answer_key.json").read_text(encoding="utf-8"))
    truth = pd.DataFrame(payload["payments"])
    expected_columns = {"payment_id", "true_invoice_id", "event", "discrepancy_id", "expected_action"}
    if set(truth.columns) != expected_columns or truth["payment_id"].duplicated().any():
        raise ValueError("Invalid answer key.")
    expected_ids = set()
    for invoices, payments in partitions.values():
        payment_ids = set(payments["payment_id"])
        expected_ids.update(payment_ids)
        rows = truth.loc[truth["payment_id"].isin(payment_ids)]
        if not set(rows["true_invoice_id"].dropna()).issubset(invoices["invoice_id"]):
            raise ValueError("An answer-key invoice would cross a split boundary.")
    if set(truth["payment_id"]) != expected_ids:
        raise ValueError("Answer key payment IDs do not exactly match the sources.")
    return payload["generation"], truth


def _prediction_rows(result: RunResult) -> pd.DataFrame:
    return pd.DataFrame({
        "payment_id": pd.Series(list(result.accepted), dtype="string"),
        "invoice_id": pd.Series(list(result.accepted.values()), dtype="string"),
    })


def _case_rows(result: RunResult) -> pd.DataFrame:
    return pd.DataFrame([
        {"case_id": case.case_id, "reason": case.reason, "priority": case.priority, "payment_id": payment_id}
        for case in result.cases for payment_id in case.payment_ids
    ], columns=["case_id", "reason", "priority", "payment_id"])


def _fraction(count: int, total: int) -> float | None:
    return count / total if total else None


def _measure(result: RunResult, truth: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    with duckdb.connect() as database:
        database.register("truth", truth)
        database.register("predictions", _prediction_rows(result))
        database.register("pairs", pairs[["payment_id", "invoice_id"]])
        counts = database.execute("""
            WITH retrieved AS (
                SELECT DISTINCT t.payment_id
                FROM truth t
                JOIN pairs c ON c.payment_id = t.payment_id AND c.invoice_id = t.true_invoice_id
            )
            SELECT count(*), count(t.true_invoice_id), count(r.payment_id),
                   count(p.invoice_id), count(*) FILTER (WHERE p.invoice_id = t.true_invoice_id),
                   count(p.invoice_id) FILTER (WHERE t.expected_action = 'review'),
                   count(DISTINCT nullif(t.discrepancy_id, ''))
            FROM truth t
            LEFT JOIN predictions p USING (payment_id)
            LEFT JOIN retrieved r USING (payment_id)
        """).fetchone()
    payments, linked, retrieved, accepted, correct, unsafe, discrepancy_total = counts
    discrepancies = truth.set_index("payment_id")["discrepancy_id"].to_dict()
    top_cases = result.cases[:20]
    found = {discrepancies[payment] for case in top_cases for payment in case.payment_ids} - {""}
    return {
        "payments": payments,
        "true_linked_payments": linked,
        "true_in_shortlist": retrieved,
        "candidate_recall": _fraction(retrieved, linked),
        "automatic_matches": accepted,
        "correct_automatic_matches": correct,
        "wrong_automatic_matches": accepted - correct,
        "unsafe_automatic_matches": unsafe,
        "auto_match_precision": _fraction(correct, accepted),
        "auto_match_coverage": _fraction(accepted, payments),
        "review_cases": len(result.cases),
        "review_cases_in_top_20": len(top_cases),
        "genuine_discrepancies_in_top_20": len(found),
        "genuine_discrepancies_available": discrepancy_total,
    }


def _calibrate(invoices, payments, pairs, truth, baseline) -> tuple[float | None, float | None, dict]:
    best = None
    for minimum, margin in product(SCORE_GRID, MARGIN_GRID):
        result = model_match(invoices, payments, pairs, min_score=minimum, min_margin=margin, baseline=baseline)
        metrics = _measure(result, truth, pairs)
        precision = metrics["auto_match_precision"] or 0
        if precision >= 0.99 and metrics["unsafe_automatic_matches"] == 0:
            quality = (metrics["automatic_matches"], precision, minimum, margin)
            if best is None or quality > best[0]:
                best = (quality, metrics)
    if best is None:
        return None, None, _measure(baseline, truth, pairs)
    quality, metrics = best
    return quality[2], quality[3], metrics


def _apply_policy(invoices, payments, pairs, baseline, min_score, min_margin) -> RunResult:
    if min_score is None:
        return RunResult(baseline.accepted, baseline.cases, pairs, baseline.reference_claims)
    return model_match(invoices, payments, pairs, min_score=min_score, min_margin=min_margin, baseline=baseline)


def _failures(invoices, payments, pairs, result, truth) -> list[dict]:
    linked_pairs = set(zip(pairs["payment_id"], pairs["invoice_id"]))
    cases = {payment: case for case in result.cases for payment in case.payment_ids}
    times = payments.set_index("payment_id")["payment_date"].to_dict()
    dates = invoices.set_index("invoice_id")["invoice_date"].to_dict()
    failures = []
    for row in truth.itertuples():
        assigned = result.accepted.get(row.payment_id)
        if assigned and assigned != row.true_invoice_id:
            failures.append({
                "kind": "wrong_automatic_match", "payment_id": row.payment_id,
                "true_invoice_id": row.true_invoice_id, "assigned_invoice_id": assigned,
                "next_check": "Obtain the bank remittance advice to confirm the supplier and intended invoice.",
            })
        elif pd.notna(row.true_invoice_id) and (row.payment_id, row.true_invoice_id) not in linked_pairs:
            case = cases.get(row.payment_id)
            delay = (pd.Timestamp(times[row.payment_id]) - pd.Timestamp(dates[row.true_invoice_id])).days
            failures.append({
                "kind": "retrieval_miss", "payment_id": row.payment_id, "true_invoice_id": row.true_invoice_id,
                "invoice_date": dates[row.true_invoice_id], "payment_date": times[row.payment_id],
                "days_from_invoice_to_payment": delay, "review_reason": case.reason if case else None,
                "search": case.search_description if case else None,
                "next_check": "Obtain remittance advice with an invoice number and check older supplier invoices.",
            })
    return sorted(failures, key=lambda miss: miss["kind"] != "wrong_automatic_match")[:5]


def source_fingerprint(data_dir: Path, *, holdout: bool = False) -> str:
    digest = sha256()
    for name in (*SOURCE_FILES, *(("cohorts.csv",) if holdout else ())):
        digest.update(name.encode("ascii"))
        digest.update((data_dir / name).read_bytes())
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _write_run(path: Path, result: RunResult, fingerprint: str) -> None:
    write_json(path, {
        "version": ARTIFACT_VERSION, "source_fingerprint": fingerprint, "accepted": result.accepted,
        "cases": [asdict(case) for case in result.cases],
        "candidate_columns": list(result.candidates.columns),
        "candidates": json.loads(result.candidates.to_json(orient="records", double_precision=15)),
        "reference_claims": result.reference_claims.to_dict(orient="records"),
    })


def _validate_saved_run(run: RunResult, invoices: pd.DataFrame, payments: pd.DataFrame) -> None:
    invoice_ids = set(invoices["invoice_id"])
    payment_ids = set(payments["payment_id"])
    accepted_invoices = set(run.accepted.values())
    reviewed = [payment for case in run.cases for payment in case.payment_ids]
    if (
        len(accepted_invoices) != len(run.accepted)
        or not accepted_invoices <= invoice_ids
        or len(reviewed) != len(set(reviewed))
        or set(reviewed) & run.accepted.keys()
        or (set(reviewed) | run.accepted.keys()) != payment_ids
        or len({case.case_id for case in run.cases}) != len(run.cases)
        or any(
            case.reason not in REASON_LABELS or not case.payment_ids or not set(case.invoice_ids) <= invoice_ids
            for case in run.cases
        )
    ):
        raise ValueError("Saved matches and cases do not form a valid reconciliation. Re-run the pipeline.")
    for pairs in (run.candidates, run.reference_claims):
        if not set(pairs["payment_id"]) <= payment_ids or not set(pairs["invoice_id"]) <= invoice_ids:
            raise ValueError("Saved comparisons reference records outside these sources. Re-run the pipeline.")


def load_model_run(data_dir: Path, artifact_dir: Path, *, holdout: bool = False) -> RunResult:
    filename = "holdout_run.json" if holdout else "model_run.json"
    saved = json.loads((artifact_dir / filename).read_text(encoding="utf-8"))
    if saved["version"] != ARTIFACT_VERSION or saved["source_fingerprint"] != source_fingerprint(data_dir, holdout=holdout):
        raise ValueError("The saved model run does not match these source files. Re-run the pipeline.")
    cases = [
        ReviewCase(**{**row, "invoice_ids": tuple(row["invoice_ids"]), "payment_ids": tuple(row["payment_ids"])})
        for row in saved["cases"]
    ]
    candidates = pd.DataFrame(saved["candidates"], columns=saved["candidate_columns"])
    reference_claims = pd.DataFrame(saved["reference_claims"], columns=["payment_id", "invoice_id", "amount_exact"])
    run = RunResult(accepted=saved["accepted"], cases=cases, candidates=candidates, reference_claims=reference_claims)
    invoices, payments = read_sources(data_dir)
    if holdout:
        invoices, payments = load_partitions(data_dir, invoices, payments)["test"]
    _validate_saved_run(run, invoices, payments)
    return run


def _write_database(path: Path, invoices, payments, baseline, improved) -> None:
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with duckdb.connect(str(temporary), config={"enable_external_access": "false"}) as database:
            for table, rows in (
                ("invoices", invoices), ("payments", payments),
                ("exact_matches", _prediction_rows(baseline)), ("model_matches", _prediction_rows(improved)),
                ("model_review_cases", _case_rows(improved)), ("model_candidates", improved.candidates),
            ):
                database.register("source_rows", rows)
                database.execute(f"CREATE TABLE {table} AS SELECT * FROM source_rows")
                database.unregister("source_rows")
        temporary.chmod(0o600)
        temporary.replace(path)


def _model_coefficients(model) -> dict:
    classifier = model.steps[-1][1] if hasattr(model, "steps") else model
    return {
        "intercept": float(classifier.intercept_[0]),
        "coefficients": dict(zip(FEATURE_COLUMNS, map(float, classifier.coef_[0]))),
        "uses_standardized_features": hasattr(model, "steps"),
    }


def run_pipeline(data_dir: Path = DEFAULT_DATA, artifact_dir: Path = DEFAULT_ARTIFACTS) -> dict:
    """Train on one split, calibrate on another, evaluate on the frozen holdout."""
    invoices, payments = read_sources(data_dir)
    partitions = load_partitions(data_dir, invoices, payments)
    metadata, truth = _load_truth(data_dir, partitions)
    training_invoices, training_payments = partitions["train"]
    training_pairs = shortlist(training_invoices, training_payments)
    training_truth = truth.loc[truth["payment_id"].isin(training_payments["payment_id"])]
    links = training_truth.set_index("payment_id")["true_invoice_id"].dropna().to_dict()
    model = fit_model(training_pairs, links)

    validation_invoices, validation_payments = partitions["validation"]
    validation_truth = truth.loc[truth["payment_id"].isin(validation_payments["payment_id"])]
    validation_baseline = exact_match(validation_invoices, validation_payments)
    validation_pairs = score_candidates(shortlist(validation_invoices, validation_payments), model)
    min_score, min_margin, validation_metrics = _calibrate(
        validation_invoices, validation_payments, validation_pairs, validation_truth, validation_baseline,
    )

    test_invoices, test_payments = partitions["test"]
    test_truth = truth.loc[truth["payment_id"].isin(test_payments["payment_id"])]
    baseline = exact_match(test_invoices, test_payments)
    test_pairs = score_candidates(shortlist(test_invoices, test_payments), model)
    improved = _apply_policy(test_invoices, test_payments, test_pairs, baseline, min_score, min_margin)
    data_stats = {
        key: {"invoices": len(source_invoices), "payments": len(source_payments)}
        for key, (source_invoices, source_payments) in partitions.items()
    }
    report = {
        "dataset": metadata, "partitions": data_stats,
        "validation_policy": {
            "mode": "baseline_only" if min_score is None else "model_assisted",
            "minimum_score": min_score, "minimum_margin": min_margin,
            "target_precision": 0.99, "target_review_required_auto_matches": 0,
        },
        "validation_metrics": validation_metrics, "baseline": _measure(baseline, test_truth, test_pairs),
        "model": _measure(improved, test_truth, test_pairs),
        "model_parameters": _model_coefficients(model),
        "failures": _failures(test_invoices, test_payments, test_pairs, improved, test_truth),
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    full_baseline = exact_match(invoices, payments)
    full_pairs = score_candidates(shortlist(invoices, payments), model)
    full_model = _apply_policy(invoices, payments, full_pairs, full_baseline, min_score, min_margin)
    _write_database(artifact_dir / "reconciliation.duckdb", invoices, payments, full_baseline, full_model)
    _write_run(artifact_dir / "model_run.json", full_model, source_fingerprint(data_dir))
    _write_run(artifact_dir / "holdout_run.json", improved, source_fingerprint(data_dir, holdout=True))
    write_json(artifact_dir / "metrics.json", report)
    return report

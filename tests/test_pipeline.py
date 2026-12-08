import json

import duckdb
import pandas as pd
import pytest

from reconciliation import pipeline
from reconciliation.data import generate_dataset
from reconciliation.matching import FEATURE_COLUMNS, shortlist


def test_generator_is_deterministic_and_no_group_crosses_a_split(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    for path in (first, second):
        generate_dataset(path, groups=12)
    assert {path.name for path in first.iterdir()} == {"invoices.csv", "payments.csv", "cohorts.csv", "answer_key.json"}
    for path in first.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()

    invoices, payments = pipeline.read_sources(first)
    partitions = pipeline.load_partitions(first, invoices, payments)
    supplier_sets = [set(group[0]["supplier_name"]) for group in partitions.values()]
    assert sum(map(len, supplier_sets)) == len(set.union(*supplier_sets))
    columns = set(shortlist(*partitions["train"]).columns)
    assert columns == set(FEATURE_COLUMNS) | {"payment_id", "invoice_id", "retrieval_rank"}

    manifest = pd.read_csv(first / "cohorts.csv")
    manifest.loc[0, "partition"] = next(part for part in partitions if part != manifest.loc[0, "partition"])
    manifest.to_csv(first / "cohorts.csv", index=False)
    with pytest.raises(ValueError, match="overlapping"):
        pipeline.load_partitions(first, invoices, payments)


def test_pipeline_produces_verified_holdout_and_validates_saved_predictions(tmp_path, monkeypatch):
    data = tmp_path / "data"
    output = tmp_path / "results"
    generate_dataset(data, groups=15)
    partitions = pipeline.load_partitions(data, *pipeline.read_sources(data))
    train_invoices, train_payments = partitions["train"]
    real_fit_model = pipeline.fit_model

    def fit_training_only(pairs, truth):
        assert set(pairs["payment_id"]) <= set(train_payments["payment_id"])
        assert set(pairs["invoice_id"]) <= set(train_invoices["invoice_id"])
        assert set(truth) <= set(train_payments["payment_id"])
        assert set(truth.values()) <= set(train_invoices["invoice_id"])
        return real_fit_model(pairs, truth)

    monkeypatch.setattr(pipeline, "fit_model", fit_training_only)
    metrics = pipeline.run_pipeline(data, output)
    assert metrics["baseline"]["payments"] == metrics["model"]["payments"] == len(partitions["test"][1])
    assert metrics["baseline"]["true_in_shortlist"] == metrics["model"]["true_in_shortlist"]
    assert metrics["model"]["automatic_matches"] == len(pipeline.load_model_run(data, output, holdout=True).accepted)
    with duckdb.connect(str(output / "reconciliation.duckdb"), read_only=True) as database:
        assert database.execute("SELECT count(*) FROM payments").fetchone()[0] == len(pipeline.read_sources(data)[1])
        assert "truth" not in {name for name, in database.execute("SHOW TABLES").fetchall()}

    saved = output / "model_run.json"
    payload = json.loads(saved.read_text())
    payload["accepted"]["PAY-INVALID"] = "INV-INVALID"
    saved.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="valid reconciliation"):
        pipeline.load_model_run(data, output)

    with (data / "payments.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="does not match"):
        pipeline.load_model_run(data, output)


def test_live_rubric_pairs_each_grade_with_the_exact_exported_note(tmp_path):
    import csv

    from reconciliation.benchmark import CRITERIA, note_fingerprint, summarize_live_grades

    rows = []
    for index in range(20):
        note = {"observation": f"Fixture {index}", "evidence_ids": [], "next_check": "Fixture action"}
        rows.append({
            "case_id": f"case-{index}", "hosted_note": note, "hosted_note_fingerprint": note_fingerprint(note),
            "template_ratings": dict.fromkeys(CRITERIA, 1),
        })
    pipeline.write_json(tmp_path / "note_benchmark.json", {
        "summary": {"hosted_model": "stub", "hosted_statuses": {"generated": 20}}, "cases": rows,
    })
    grades = tmp_path / "manual_scores.csv"
    with grades.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", "hosted_note_fingerprint", *CRITERIA, "unsupported_claims"])
        for index, row in enumerate(rows):
            downgrade = index == 0
            writer.writerow([
                row["case_id"], row["hosted_note_fingerprint"], int(not downgrade), int(not downgrade), 1, 1,
                "Claim absent from the source" if downgrade else "none",
            ])
    result = summarize_live_grades(tmp_path, grades)
    assert result["template_paired_subset"]["cases"] == result["hosted"]["cases"] == 20
    assert result["hosted"]["passes"]["evidence_support"] == 19
    assert result["unsupported_claims"] == [{"case_id": "case-0", "description": "Claim absent from the source"}]

    grades.write_text(grades.read_text().replace(rows[0]["hosted_note_fingerprint"], "stale", 1))
    with pytest.raises(ValueError, match="does not match"):
        summarize_live_grades(tmp_path, grades)

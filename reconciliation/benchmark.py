"""Export paired notes and aggregate manual blindable grades."""

from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from .notes import build_evidence, configured_model, get_review_note, template_note
from .pipeline import load_model_run, read_sources, source_fingerprint, write_json

CRITERIA = ("factual_accuracy", "evidence_support", "preserved_uncertainty", "next_check_usefulness")


def note_fingerprint(note: dict) -> str:
    serialized = json.dumps(note, sort_keys=True, ensure_ascii=True)
    return sha256(serialized.encode()).hexdigest()


def _score_summary(ratings: list[dict]) -> dict:
    return {"cases": len(ratings), "passes": {criterion: sum(row[criterion] for row in ratings) for criterion in CRITERIA}}


def _ratings(row: dict) -> dict:
    values = {criterion: int(row[criterion]) for criterion in CRITERIA}
    if set(values.values()) - {0, 1}:
        raise ValueError("Each rubric score must be 0 or 1.")
    return values


def run_note_benchmark(data_dir: Path, artifact_dir: Path, benchmark_path: Path, cache: Path, *, live: bool) -> dict:
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    if benchmark["source_fingerprint"] != source_fingerprint(data_dir, holdout=True):
        raise ValueError("The hand-checked benchmark requires the default seeded dataset and split.")
    run = load_model_run(data_dir, artifact_dir, holdout=True)
    invoices, payments = read_sources(data_dir)
    cases = {case.case_id: case for case in run.cases}
    definitions = benchmark["cases"]
    if len({row["case_id"] for row in definitions}) != len(definitions) or len(definitions) < 20:
        raise ValueError("The benchmark requires at least 20 distinct hand-checked cases.")

    exported = []
    for definition in definitions:
        case_id = definition["case_id"]
        evidence = build_evidence(cases[case_id], payments, invoices, run.candidates)
        baseline = template_note(evidence).model_dump()
        if note_fingerprint(baseline) != definition["template_fingerprint"]:
            raise ValueError(f"Template wording changed for {case_id}. Recheck its manual rubric first.")
        draft = get_review_note(evidence, cache, use_llm=live)
        hosted = draft.note.model_dump() if draft.source == "llm" else None
        exported.append({
            "case_id": case_id, "reason": evidence.reason,
            "hand_checked_evidence": definition["hand_checked_evidence"],
            "hand_checked_next_check": definition["hand_checked_next_check"],
            "case_evidence": evidence.api_payload(), "template_note": baseline,
            "template_ratings": _ratings(definition["template_ratings"]), "hosted_note": hosted,
            "hosted_note_fingerprint": note_fingerprint(hosted) if hosted else None, "hosted_status": draft.status,
        })

    status_counts = dict(Counter(row["hosted_status"] for row in exported))
    hosted_count = sum(row["hosted_note"] is not None for row in exported)
    summary = {
        "template": _score_summary([row["template_ratings"] for row in exported]),
        "hosted_model": configured_model(), "hosted_notes_available": hosted_count,
        "hosted_statuses": status_counts,
        "hosted_rubric": "Awaiting manual grades" if hosted_count >= 20 else "Fewer than 20 hosted notes available",
    }
    write_json(artifact_dir / "note_benchmark.json", {"summary": summary, "cases": exported})
    grades_path = artifact_dir / "hosted_grades_to_fill.csv"
    with grades_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", "hosted_note_fingerprint", *CRITERIA, "unsupported_claims"])
        for row in exported:
            if row["hosted_note"] is not None:
                writer.writerow([row["case_id"], row["hosted_note_fingerprint"], "", "", "", "", ""])
    return summary


def summarize_live_grades(artifact_dir: Path, grades_path: Path) -> dict:
    export = json.loads((artifact_dir / "note_benchmark.json").read_text(encoding="utf-8"))
    cases = {row["case_id"]: row for row in export["cases"] if row["hosted_note"] is not None}
    with grades_path.open(encoding="utf-8", newline="") as stream:
        grades = list(csv.DictReader(stream))
    if len(grades) < 20 or len({row["case_id"] for row in grades}) != len(grades):
        raise ValueError("Grade at least 20 distinct hosted notes for a paired comparison.")
    for grade in grades:
        case = cases.get(grade["case_id"])
        if not case or grade["hosted_note_fingerprint"] != case["hosted_note_fingerprint"]:
            raise ValueError("A grade does not match a hosted note in the current export.")
        if not grade["unsupported_claims"].strip():
            raise ValueError("Describe unsupported claims for each note or enter 'none'.")
    summary = {
        "hosted_model": export["summary"]["hosted_model"],
        "template_paired_subset": _score_summary([cases[row["case_id"]]["template_ratings"] for row in grades]),
        "hosted": _score_summary([_ratings(row) for row in grades]),
        "hosted_statuses": export["summary"]["hosted_statuses"],
        "unsupported_claims": [
            {"case_id": row["case_id"], "description": row["unsupported_claims"]}
            for row in grades if row["unsupported_claims"].strip().casefold() != "none"
        ],
    }
    write_json(artifact_dir / "note_rubric_results.json", summary)
    return summary
